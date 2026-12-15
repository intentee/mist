use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_f64_transformer::reference_transformer::ReferenceTransformer;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::kv_cell_location::KvCellLocation;
use crate::reference_backend_error::ReferenceBackendError;
use crate::reference_page::ReferencePage;
use crate::reference_sequence_pages::ReferenceSequencePages;
use crate::reference_sequence_slot::ReferenceSequenceSlot;

#[derive(Debug)]
pub struct ReferenceBackend {
    transformer: ReferenceTransformer,
    profile: BackendProfile,
    sequence_slots: BTreeMap<u32, ReferenceSequenceSlot>,
    pages: BTreeMap<u32, ReferencePage>,
    forwarded_token_count: usize,
    embedding_row_count: u32,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
}

impl ReferenceBackend {
    /// # Errors
    ///
    /// Returns the [`ReferenceBackendError`] of a profile whose batch rows or whose model's embedding rows cannot be numbered, or whose recurrent state pages disagree with the model.
    pub fn new(
        transformer: ReferenceTransformer,
        profile: BackendProfile,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Result<Self, ReferenceBackendError> {
        match [
            transformer.carries_recurrent_state(),
            profile.kv_pages_per_recurrent_state > 0,
        ] {
            [true, false] => Err(ReferenceBackendError::NoRecurrentStatePagesForStatefulModel),
            [false, true] => Err(
                ReferenceBackendError::RecurrentStatePagesForStatelessModel {
                    profile_page_count: profile.kv_pages_per_recurrent_state,
                },
            ),
            [true, true] | [false, false] => Ok(()),
        }?;

        let embedding_row_count = u32::try_from(transformer.embedding_row_count())
            .map_err(ReferenceBackendError::EmbeddingRowCountExceedsU32)?;
        let batch_row_capacity = u32::try_from(profile.batch_row_capacity)
            .map_err(ReferenceBackendError::BatchRowCapacityExceedsU32)?;

        Ok(Self {
            transformer,
            profile,
            sequence_slots: (0..batch_row_capacity)
                .map(|sequence_slot| {
                    (
                        sequence_slot,
                        ReferenceSequenceSlot {
                            pages: ReferenceSequencePages::NotAssigned,
                        },
                    )
                })
                .collect(),
            pages: BTreeMap::new(),
            forwarded_token_count: 0,
            embedding_row_count,
            vocabulary_token_ids,
        })
    }

    #[must_use]
    pub const fn forwarded_token_count(&self) -> usize {
        self.forwarded_token_count
    }

    fn check_recurrent_state_pages(
        pages: &BTreeMap<u32, ReferencePage>,
        state_pages: &[u32],
        kv_prefix_token_ids: &[u32],
        mismatch: impl Fn(u32) -> ReferenceBackendError,
        page_holds_kv_cells: impl Fn(u32) -> ReferenceBackendError,
        page_not_saved: impl Fn(u32) -> ReferenceBackendError,
    ) -> Result<(), ReferenceBackendError> {
        state_pages
            .iter()
            .try_for_each(|&state_page| match pages.get(&state_page) {
                Some(ReferencePage::RecurrentState { token_ids }) => {
                    if token_ids == kv_prefix_token_ids {
                        Ok(())
                    } else {
                        Err(mismatch(state_page))
                    }
                }
                Some(ReferencePage::KvCells { .. }) => Err(page_holds_kv_cells(state_page)),
                None => Err(page_not_saved(state_page)),
            })
    }

    fn check_recurrent_state_source(
        transformer: &ReferenceTransformer,
        pages: &BTreeMap<u32, ReferencePage>,
        sequence_slot: u32,
        recurrent_state_pages: &[u32],
        recurrent_state_source: &RecurrentStateSource,
        kv_prefix_token_ids: &[u32],
    ) -> Result<(), ReferenceBackendError> {
        match recurrent_state_source {
            RecurrentStateSource::Zeroed => {
                if kv_prefix_token_ids.is_empty() {
                    Ok(())
                } else {
                    Err(ReferenceBackendError::ZeroedStateWithNonEmptyKvPrefix {
                        sequence_slot,
                        kv_prefix_token_count: kv_prefix_token_ids.len(),
                    })
                }
            }
            RecurrentStateSource::Resident => Self::check_recurrent_state_pages(
                pages,
                recurrent_state_pages,
                kv_prefix_token_ids,
                |recurrent_state_page| ReferenceBackendError::ResidentStateDoesNotMatchKvPrefix {
                    sequence_slot,
                    recurrent_state_page,
                },
                |recurrent_state_page| ReferenceBackendError::RecurrentStatePageHoldsKvCells {
                    sequence_slot,
                    recurrent_state_page,
                },
                |recurrent_state_page| ReferenceBackendError::RecurrentStatePageNeverWritten {
                    sequence_slot,
                    recurrent_state_page,
                },
            ),
            RecurrentStateSource::Snapshot { snapshot_kv_pages } => {
                if snapshot_kv_pages.is_empty() && transformer.carries_recurrent_state() {
                    return Err(ReferenceBackendError::SnapshotHoldingNoPages { sequence_slot });
                }

                Self::check_recurrent_state_pages(
                    pages,
                    snapshot_kv_pages,
                    kv_prefix_token_ids,
                    |snapshot_kv_page| ReferenceBackendError::SnapshotKvPageDoesNotMatchKvPrefix {
                        snapshot_kv_page,
                    },
                    |snapshot_kv_page| ReferenceBackendError::SnapshotKvPageHoldsKvCells {
                        snapshot_kv_page,
                    },
                    |snapshot_kv_page| ReferenceBackendError::SnapshotKvPageNotSaved {
                        snapshot_kv_page,
                    },
                )
            }
        }
    }

    const fn highest_logits_output(
        highest_vocabulary_logits: Vec<HighestLogit>,
    ) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits,
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn kv_cell_location(
        kv_page_table: &[u32],
        tokens_per_kv_page: NonZeroU64,
        position: u64,
    ) -> Result<KvCellLocation, ReferenceBackendError> {
        usize::try_from(position / tokens_per_kv_page)
            .map_err(ReferenceBackendError::PositionExceedsUsize)
            .and_then(|page_index| {
                kv_page_table.get(page_index).copied().ok_or(
                    ReferenceBackendError::KvPageTableTooShort {
                        position,
                        kv_page_count: kv_page_table.len(),
                    },
                )
            })
            .map(|kv_page| KvCellLocation {
                kv_page,
                page_offset: position % tokens_per_kv_page,
            })
    }

    fn kv_cell_token_id(
        pages: &BTreeMap<u32, ReferencePage>,
        KvCellLocation {
            kv_page,
            page_offset,
        }: KvCellLocation,
    ) -> Result<u32, ReferenceBackendError> {
        match pages.get(&kv_page) {
            Some(ReferencePage::KvCells { token_ids }) => token_ids
                .get(&page_offset)
                .copied()
                .ok_or(ReferenceBackendError::KvCellNotWritten {
                    kv_page,
                    page_offset,
                }),
            Some(ReferencePage::RecurrentState { .. }) => {
                Err(ReferenceBackendError::KvPageHoldsRecurrentState { kv_page })
            }
            None => Err(ReferenceBackendError::KvCellNotWritten {
                kv_page,
                page_offset,
            }),
        }
    }

    fn kv_prefix_token_ids(
        pages: &BTreeMap<u32, ReferencePage>,
        kv_page_table: &[u32],
        tokens_per_kv_page: NonZeroU64,
        first_new_token_position: u32,
    ) -> Result<Vec<u32>, ReferenceBackendError> {
        (0..u64::from(first_new_token_position))
            .map(|position| {
                Self::kv_cell_location(kv_page_table, tokens_per_kv_page, position)
                    .and_then(|location| Self::kv_cell_token_id(pages, location))
            })
            .collect()
    }

    fn readout_output(
        transformer: &ReferenceTransformer,
        vocabulary_token_ids: &AllowedTokenIdSet,
        readout: &SequenceReadout,
        new_final_hidden_states: &[Vec<f64>],
    ) -> Result<SequenceReadoutOutput, ReferenceBackendError> {
        let last_new_token_logits = || {
            new_final_hidden_states
                .last()
                .map(|final_hidden_state| {
                    transformer.logits_of_final_hidden_state(final_hidden_state)
                })
                .into_iter()
        };

        match readout {
            SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                disallowed_token_ids,
            } => last_new_token_logits()
                .map(|logits| {
                    HighestLogit::of_logits(logits, |token_id| {
                        vocabulary_token_ids.contains(token_id)
                            && !disallowed_token_ids.contains(&token_id)
                    })
                    .map_err(ReferenceBackendError::HighestVocabularyLogitNotFound)
                })
                .collect::<Result<Vec<HighestLogit>, ReferenceBackendError>>()
                .map(Self::highest_logits_output),
            SequenceReadout::LastNewTokenHighestVocabularyLogit => last_new_token_logits()
                .map(|logits| {
                    HighestLogit::of_logits(logits, |token_id| {
                        vocabulary_token_ids.contains(token_id)
                    })
                    .map_err(ReferenceBackendError::HighestVocabularyLogitNotFound)
                })
                .collect::<Result<Vec<HighestLogit>, ReferenceBackendError>>()
                .map(Self::highest_logits_output),
            SequenceReadout::LastNewTokenSampled {
                sampling,
                allowed_token_mask,
                disallowed_token_ids,
                sequence_position,
            } => last_new_token_logits()
                .map(|logits| {
                    Self::sample_reference_logits(
                        logits,
                        vocabulary_token_ids,
                        allowed_token_mask.as_deref(),
                        disallowed_token_ids,
                        *sampling,
                        *sequence_position,
                    )
                })
                .collect::<Result<Vec<SampledTokenLogit>, ReferenceBackendError>>()
                .map(Self::sampled_logits_output),
            SequenceReadout::LastNewTokenSelectedLogits { token_ids } => last_new_token_logits()
                .map(|logits| Self::selected_token_logits(&logits, token_ids))
                .collect::<Result<Vec<Vec<TokenLogit>>, ReferenceBackendError>>()
                .map(|selected_token_logit_rows| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: Vec::new(),
                    sampled_token_logits: Vec::new(),
                    selected_token_logit_rows,
                }),
            SequenceReadout::LastNewTokenLogits => {
                Ok(Self::vectors_output(last_new_token_logits().collect()))
            }
            SequenceReadout::Nothing => Ok(Self::vectors_output(Vec::new())),
            SequenceReadout::EveryNewTokenSpeculativeVerify { rows } => new_final_hidden_states
                .iter()
                .zip(rows)
                .map(|(final_hidden_state, row)| {
                    Self::sample_reference_logits(
                        transformer.logits_of_final_hidden_state(final_hidden_state),
                        vocabulary_token_ids,
                        row.allowed_token_mask.as_deref(),
                        &row.disallowed_token_ids,
                        row.sampling,
                        row.sequence_position,
                    )
                })
                .collect::<Result<Vec<SampledTokenLogit>, ReferenceBackendError>>()
                .map(Self::sampled_logits_output),
            SequenceReadout::EveryNewTokenLogits => Ok(Self::vectors_output(
                new_final_hidden_states
                    .iter()
                    .map(|final_hidden_state| {
                        transformer.logits_of_final_hidden_state(final_hidden_state)
                    })
                    .collect(),
            )),
        }
    }

    fn run_sequence(
        &mut self,
        ScheduledSequence {
            sequence_slot,
            pages_source,
            first_new_token_position,
            new_token_ids,
            readout,
            recurrent_state_source,
            recurrent_state_snapshot_saves,
        }: &ScheduledSequence,
    ) -> Result<SequenceReadoutOutput, ReferenceBackendError> {
        let Self {
            transformer,
            profile,
            sequence_slots,
            pages,
            forwarded_token_count,
            vocabulary_token_ids,
            ..
        } = self;
        let tokens_per_kv_page = profile.tokens_per_kv_page;
        let ReferenceSequenceSlot {
            pages: sequence_pages,
        } = sequence_slots.get_mut(sequence_slot).ok_or(
            ReferenceBackendError::SequenceSlotOutsideProfile {
                sequence_slot: *sequence_slot,
            },
        )?;

        match pages_source {
            SequencePagesSource::Assigned {
                kv_pages,
                recurrent_state_pages,
            } => {
                if recurrent_state_pages.len() as u64 != profile.kv_pages_per_recurrent_state {
                    return Err(
                        ReferenceBackendError::RecurrentStatePageCountDiffersFromProfile {
                            sequence_slot: *sequence_slot,
                            assigned_page_count: recurrent_state_pages.len(),
                            profile_page_count: profile.kv_pages_per_recurrent_state,
                        },
                    );
                }

                *sequence_pages = ReferenceSequencePages::Assigned {
                    kv_pages: kv_pages.clone(),
                    recurrent_state_pages: recurrent_state_pages.clone(),
                };
            }
            SequencePagesSource::Resident => {}
        }

        let ReferenceSequencePages::Assigned {
            kv_pages,
            recurrent_state_pages,
        } = sequence_pages
        else {
            return Err(ReferenceBackendError::SequencePagesNotResident {
                sequence_slot: *sequence_slot,
            });
        };
        let mut tokens = Self::kv_prefix_token_ids(
            pages,
            kv_pages,
            tokens_per_kv_page,
            *first_new_token_position,
        )?;
        let held_token_count = tokens.len();

        Self::check_recurrent_state_source(
            transformer,
            pages,
            *sequence_slot,
            recurrent_state_pages,
            recurrent_state_source,
            &tokens,
        )?;
        tokens.extend(new_token_ids);
        *forwarded_token_count = forwarded_token_count.saturating_add(new_token_ids.len());

        for (position, &token_id) in (u64::from(*first_new_token_position)..).zip(new_token_ids) {
            let location = Self::kv_cell_location(kv_pages, tokens_per_kv_page, position)?;

            Self::write_kv_cell(pages, location, token_id);
        }

        Self::save_snapshots(
            pages,
            &tokens,
            held_token_count,
            *first_new_token_position,
            new_token_ids.len(),
            recurrent_state_snapshot_saves,
        )?;

        let new_final_hidden_states: Vec<Vec<f64>> = transformer
            .final_hidden_states(&tokens)
            .map_err(ReferenceBackendError::ReferenceTransformer)?
            .into_iter()
            .skip(held_token_count)
            .collect();

        for &recurrent_state_page in recurrent_state_pages.iter() {
            pages.insert(
                recurrent_state_page,
                ReferencePage::RecurrentState {
                    token_ids: tokens.clone(),
                },
            );
        }

        Self::readout_output(
            transformer,
            vocabulary_token_ids,
            readout,
            &new_final_hidden_states,
        )
    }

    fn sample_reference_logits(
        logits: Vec<f64>,
        vocabulary_token_ids: &AllowedTokenIdSet,
        allowed_token_mask: Option<&AllowedTokenIdSet>,
        disallowed_token_ids: &BTreeSet<u32>,
        sampling: RowSamplingMode,
        sequence_position: u32,
    ) -> Result<SampledTokenLogit, ReferenceBackendError> {
        match FiniteLogits::new(logits) {
            Err(FiniteLogitsError::NonFiniteLogit { token_id }) => {
                Ok(SampledTokenLogit::NonFinite {
                    lowest_non_finite_token_id: token_id,
                })
            }
            Err(error) => Err(ReferenceBackendError::HighestVocabularyLogitNotFound(error)),
            Ok(finite) => {
                let retained = finite.retaining(|token_id| {
                    vocabulary_token_ids.contains(token_id)
                        && allowed_token_mask.is_none_or(|mask| mask.contains(token_id))
                        && !disallowed_token_ids.contains(&token_id)
                });
                match retained {
                    Err(FiniteLogitsError::NoAllowedTokenId) => {
                        Ok(SampledTokenLogit::NoAllowedTokenId)
                    }
                    Err(error) => Err(ReferenceBackendError::HighestVocabularyLogitNotFound(error)),
                    Ok(allowed) => match sampling {
                        RowSamplingMode::Greedy => {
                            Ok(SampledTokenLogit::Sampled(allowed.highest()))
                        }
                        RowSamplingMode::TopKTopP(spec) => Ok(SampledTokenLogit::Sampled(
                            TopKTopPSampler::from_spec(spec).sample(&allowed, sequence_position),
                        )),
                    },
                }
            }
        }
    }

    const fn sampled_logits_output(
        sampled_token_logits: Vec<SampledTokenLogit>,
    ) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits,
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn save_snapshots(
        pages: &mut BTreeMap<u32, ReferencePage>,
        tokens: &[u32],
        held_token_count: usize,
        first_new_token_position: u32,
        new_token_count: usize,
        recurrent_state_snapshot_saves: &[RecurrentStateSnapshotSave],
    ) -> Result<(), ReferenceBackendError> {
        recurrent_state_snapshot_saves.iter().try_for_each(
            |RecurrentStateSnapshotSave {
                 token_count,
                 snapshot_kv_pages,
             }| {
                usize::try_from(*token_count)
                    .map_err(ReferenceBackendError::PositionExceedsUsize)
                    .and_then(|snapshot_length| {
                        (snapshot_length >= held_token_count)
                            .then(|| tokens.get(..snapshot_length))
                            .flatten()
                            .ok_or(ReferenceBackendError::SnapshotTokenCountOutsideStep {
                                token_count: *token_count,
                                first_new_token_position,
                                new_token_count,
                            })
                    })
                    .map(|snapshot_tokens| {
                        for &snapshot_kv_page in snapshot_kv_pages {
                            pages.insert(
                                snapshot_kv_page,
                                ReferencePage::RecurrentState {
                                    token_ids: snapshot_tokens.to_vec(),
                                },
                            );
                        }
                    })
            },
        )
    }

    fn selected_token_logits(
        logits: &[f64],
        token_ids: &[u32],
    ) -> Result<Vec<TokenLogit>, ReferenceBackendError> {
        token_ids
            .iter()
            .map(|&token_id| {
                usize::try_from(token_id)
                    .ok()
                    .and_then(|index| logits.get(index).copied())
                    .map(|logit| TokenLogit { token_id, logit })
                    .ok_or(ReferenceBackendError::SelectedLogitTokenOutOfVocabulary {
                        token_id,
                        vocabulary_size: logits.len(),
                    })
            })
            .collect()
    }

    const fn vectors_output(vectors: Vec<Vec<f64>>) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors,
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn write_kv_cell(
        pages: &mut BTreeMap<u32, ReferencePage>,
        KvCellLocation {
            kv_page,
            page_offset,
        }: KvCellLocation,
        token_id: u32,
    ) {
        let mut token_ids = match pages.remove(&kv_page) {
            Some(ReferencePage::KvCells { token_ids }) => token_ids,
            Some(ReferencePage::RecurrentState { .. }) | None => BTreeMap::new(),
        };

        token_ids.insert(page_offset, token_id);
        pages.insert(kv_page, ReferencePage::KvCells { token_ids });
    }
}

impl Backend for ReferenceBackend {
    type Error = ReferenceBackendError;
    type PendingStep = BackendStepOutput;

    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        Ok(pending_step)
    }

    fn embedding_row_count(&self) -> u32 {
        self.embedding_row_count
    }

    fn enqueue_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<Self::PendingStep, Self::Error> {
        sequences
            .iter()
            .map(|sequence| self.run_sequence(sequence))
            .collect::<Result<Vec<SequenceReadoutOutput>, ReferenceBackendError>>()
            .map(|sequences| BackendStepOutput { sequences })
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::backend::Backend;
    use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
    use mist_backend::backend_profile::BackendProfile;
    use mist_backend::backend_step::BackendStep;
    use mist_backend::backend_step_output::BackendStepOutput;
    use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
    use mist_backend::recurrent_state_source::RecurrentStateSource;
    use mist_backend::scheduled_sequence::ScheduledSequence;
    use mist_backend::sequence_pages_source::SequencePagesSource;
    use mist_backend::sequence_readout::SequenceReadout;
    use mist_backend::sequence_readout_output::SequenceReadoutOutput;
    use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
    use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
    use mist_decoder_layout_fixtures::tiny_full_attention_decoder::tiny_full_attention_decoder;
    use mist_decoder_layout_fixtures::tiny_hybrid_decoder::tiny_hybrid_decoder;
    use mist_f64_transformer::reference_tensor_values::ReferenceTensorValues;
    use mist_f64_transformer::reference_transformer::ReferenceTransformer;
    use mist_token_sampler::highest_logit::HighestLogit;
    use mist_token_sampler::row_sampling_mode::RowSamplingMode;
    use mist_token_sampler::token_logit::TokenLogit;
    use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

    use super::ReferenceBackend;
    use crate::reference_backend_error::ReferenceBackendError;

    fn backend_profile(kv_pages_per_recurrent_state: u64) -> BackendProfile {
        BackendProfile {
            tokens_per_kv_page: NonZeroU64::MIN,
            max_kv_pages_per_sequence: 1,
            step_token_budget: NonZeroU64::MIN,
            batch_row_capacity: 2,
            kv_pages_per_recurrent_state,
            memory_footprint: BackendMemoryFootprint {
                weights_and_workspace_bytes: 0,
                graph_pool_bytes: 0,
                host_pinned_memory_bytes: 0,
                bytes_per_kv_page: NonZeroU64::MIN,
                bytes_per_recurrent_state_slot: 0,
                bytes_per_recurrent_state_snapshot_slot: 0,
                recurrent_state_slot_count: 0,
                recurrent_state_snapshot_slot_count: 0,
            },
        }
    }

    fn reference_backend_of_profile(
        transformer: ReferenceTransformer,
        kv_pages_per_recurrent_state: u64,
    ) -> Result<ReferenceBackend, ReferenceBackendError> {
        ReferenceBackend::new(
            transformer,
            backend_profile(kv_pages_per_recurrent_state),
            Arc::new(AllowedTokenIdSet {
                bit_words: Vec::new(),
            }),
        )
    }

    fn reference_backend(transformer: ReferenceTransformer) -> ReferenceBackend {
        let kv_pages_per_recurrent_state = u64::from(transformer.carries_recurrent_state());

        reference_backend_of_profile(transformer, kv_pages_per_recurrent_state).unwrap()
    }

    fn without_recurrent_state_pages(scheduled_sequence: ScheduledSequence) -> ScheduledSequence {
        match scheduled_sequence.pages_source {
            SequencePagesSource::Assigned { kv_pages, .. } => ScheduledSequence {
                pages_source: SequencePagesSource::Assigned {
                    kv_pages,
                    recurrent_state_pages: Vec::new(),
                },
                ..scheduled_sequence
            },
            SequencePagesSource::Resident => scheduled_sequence,
        }
    }

    fn reference_transformer_of(spec: SyntheticDecoderSpec) -> ReferenceTransformer {
        let DecoderLayoutAndTensorSchemas {
            decoder_layout,
            tensor_schemas,
        } = spec.decoder_layout_and_tensor_schemas().unwrap();
        let tensor_values = ReferenceTensorValues::read_synthetic_shard(&tensor_schemas).unwrap();

        ReferenceTransformer::from_decoder_layout(&decoder_layout, tensor_values).unwrap()
    }

    fn tiny_hybrid_transformer() -> ReferenceTransformer {
        reference_transformer_of(tiny_hybrid_decoder())
    }

    fn sequence(
        sequence_slot: u32,
        kv_page_table: Vec<u32>,
        first_new_token_position: u32,
        new_token_ids: Vec<u32>,
        recurrent_state_source: RecurrentStateSource,
    ) -> ScheduledSequence {
        ScheduledSequence {
            sequence_slot,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: kv_page_table,
                recurrent_state_pages: vec![sequence_slot.saturating_add(100)],
            },
            first_new_token_position,
            new_token_ids,
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source,
            recurrent_state_snapshot_saves: Vec::new(),
        }
    }

    fn step(
        first_new_token_position: u32,
        new_token_ids: Vec<u32>,
        readout: SequenceReadout,
    ) -> BackendStep {
        BackendStep {
            sequences: vec![if first_new_token_position == 0 {
                ScheduledSequence {
                    readout,
                    ..sequence(
                        0,
                        (0..8).collect(),
                        0,
                        new_token_ids,
                        RecurrentStateSource::Zeroed,
                    )
                }
            } else {
                ScheduledSequence {
                    readout,
                    pages_source: SequencePagesSource::Resident,
                    ..sequence(
                        0,
                        Vec::new(),
                        first_new_token_position,
                        new_token_ids,
                        RecurrentStateSource::Resident,
                    )
                }
            }],
        }
    }

    fn run(
        backend: &mut ReferenceBackend,
        scheduled_sequence: ScheduledSequence,
    ) -> Result<Vec<Vec<f64>>, ReferenceBackendError> {
        backend
            .run_step(&BackendStep {
                sequences: vec![scheduled_sequence],
            })
            .map(|BackendStepOutput { sequences }| sequences.into_iter().next().unwrap().vectors)
    }

    fn last_row(backend: &mut ReferenceBackend, scheduled_sequence: ScheduledSequence) -> Vec<f64> {
        run(backend, scheduled_sequence)
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
    }

    fn prefill_with_snapshot(
        backend: &mut ReferenceBackend,
        sequence_slot: u32,
        kv_page_table: Vec<u32>,
        new_token_ids: Vec<u32>,
        snapshot_kv_pages: Vec<u32>,
    ) {
        last_row(
            backend,
            ScheduledSequence {
                recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                    token_count: 2,
                    snapshot_kv_pages,
                }],
                ..sequence(
                    sequence_slot,
                    kv_page_table,
                    0,
                    new_token_ids,
                    RecurrentStateSource::Zeroed,
                )
            },
        );
    }

    fn whole_sequence_logits(token_ids: &[u32]) -> Vec<Vec<f64>> {
        tiny_hybrid_transformer()
            .logits_per_position(token_ids)
            .unwrap()
    }

    #[test]
    fn decode_after_prefill_matches_one_pass_over_the_whole_sequence() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        backend
            .run_step(&step(0, vec![3, 7], SequenceReadout::Nothing))
            .unwrap();

        assert_eq!(
            backend
                .run_step(&step(2, vec![11], SequenceReadout::LastNewTokenLogits))
                .unwrap()
                .sequences
                .first()
                .unwrap()
                .vectors,
            whole_sequence_logits(&[3, 7, 11]).get(2..).unwrap()
        );
    }

    #[test]
    fn request_for_every_new_token_returns_one_row_per_new_token() {
        assert_eq!(
            reference_backend(tiny_hybrid_transformer())
                .run_step(&step(
                    0,
                    vec![3, 7, 11],
                    SequenceReadout::EveryNewTokenLogits
                ))
                .unwrap()
                .sequences
                .first()
                .unwrap()
                .vectors,
            whole_sequence_logits(&[3, 7, 11])
        );
    }

    #[test]
    fn speculative_verify_readout_samples_every_verify_row() {
        let rows = vec![
            SpeculativeVerifyRow {
                sampling: RowSamplingMode::Greedy,
                allowed_token_mask: None,
                disallowed_token_ids: Arc::new(BTreeSet::new()),
                sequence_position: 0,
                draft_token_id: Some(7),
            },
            SpeculativeVerifyRow {
                sampling: RowSamplingMode::Greedy,
                allowed_token_mask: None,
                disallowed_token_ids: Arc::new(BTreeSet::new()),
                sequence_position: 1,
                draft_token_id: None,
            },
        ];
        let output = reference_backend(tiny_hybrid_transformer())
            .run_step(&step(
                0,
                vec![3, 7],
                SequenceReadout::EveryNewTokenSpeculativeVerify { rows },
            ))
            .unwrap();
        assert_eq!(
            output.sequences.first().unwrap().sampled_token_logits.len(),
            2
        );
    }

    #[test]
    fn zeroed_recurrent_state_source_discards_the_previous_state_of_the_sequence_slot() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        backend
            .run_step(&step(0, vec![3, 7], SequenceReadout::Nothing))
            .unwrap();

        assert_eq!(
            backend
                .run_step(&step(0, vec![11], SequenceReadout::LastNewTokenLogits))
                .unwrap()
                .sequences
                .first()
                .unwrap()
                .vectors,
            whole_sequence_logits(&[11])
        );
    }

    #[test]
    fn new_tokens_that_skip_positions_are_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_hybrid_transformer()),
                sequence(
                    0,
                    (0..8).collect(),
                    5,
                    vec![3],
                    RecurrentStateSource::Resident
                )
            ),
            Err(ReferenceBackendError::KvCellNotWritten {
                kv_page: 0,
                page_offset: 0,
            })
        ));
    }

    #[test]
    fn resident_pages_of_a_sequence_slot_never_assigned_any_are_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_hybrid_transformer()),
                ScheduledSequence {
                    pages_source: SequencePagesSource::Resident,
                    ..sequence(0, Vec::new(), 0, vec![3], RecurrentStateSource::Zeroed)
                }
            ),
            Err(ReferenceBackendError::SequencePagesNotResident { sequence_slot: 0 })
        ));
    }

    #[test]
    fn kv_page_table_shorter_than_the_sequence_is_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_hybrid_transformer()),
                sequence(0, vec![0], 0, vec![3, 7], RecurrentStateSource::Zeroed)
            ),
            Err(ReferenceBackendError::KvPageTableTooShort {
                position: 1,
                kv_page_count: 1,
            })
        ));
    }

    #[test]
    fn snapshot_resumes_another_sequence_slot_after_its_saved_tokens() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        prefill_with_snapshot(&mut backend, 0, vec![0, 1, 2], vec![3, 7, 11], vec![5]);

        assert_eq!(
            last_row(
                &mut backend,
                sequence(
                    1,
                    vec![0, 1, 6],
                    2,
                    vec![13],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: vec![5]
                    }
                )
            ),
            whole_sequence_logits(&[3, 7, 13]).pop().unwrap()
        );
    }

    #[test]
    fn snapshots_holding_no_pages_resume_the_prefix_their_kv_pages_hold() {
        let transformer = reference_transformer_of(tiny_full_attention_decoder());
        let mut backend = reference_backend(transformer.clone());
        let prefill = |sequence_slot: u32, kv_page_table: Vec<u32>, new_token_ids: Vec<u32>| {
            without_recurrent_state_pages(ScheduledSequence {
                recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                    token_count: 2,
                    snapshot_kv_pages: Vec::new(),
                }],
                ..sequence(
                    sequence_slot,
                    kv_page_table,
                    0,
                    new_token_ids,
                    RecurrentStateSource::Zeroed,
                )
            })
        };

        last_row(&mut backend, prefill(0, vec![0, 1, 2], vec![3, 7, 11]));
        last_row(&mut backend, prefill(1, vec![3, 4, 5], vec![13, 17, 19]));

        assert_eq!(
            last_row(
                &mut backend,
                without_recurrent_state_pages(sequence(
                    0,
                    vec![0, 1, 6],
                    2,
                    vec![23],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: Vec::new()
                    }
                ))
            ),
            transformer
                .logits_per_position(&[3, 7, 23])
                .unwrap()
                .pop()
                .unwrap()
        );
    }

    #[test]
    fn snapshot_holding_no_pages_is_rejected_for_a_model_with_recurrent_state() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        prefill_with_snapshot(&mut backend, 0, vec![0, 1, 2], vec![3, 7, 11], vec![5]);

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    1,
                    vec![0, 1, 6],
                    2,
                    vec![13],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: Vec::new()
                    }
                )
            ),
            Err(ReferenceBackendError::SnapshotHoldingNoPages { sequence_slot: 1 })
        ));
    }

    #[test]
    fn snapshot_token_count_before_the_new_tokens_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(
                0,
                vec![0, 1, 2],
                0,
                vec![3, 7],
                RecurrentStateSource::Zeroed,
            ),
        );

        assert!(matches!(
            run(
                &mut backend,
                ScheduledSequence {
                    recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                        token_count: 1,
                        snapshot_kv_pages: vec![5],
                    }],
                    ..sequence(
                        0,
                        vec![0, 1, 2],
                        2,
                        vec![11],
                        RecurrentStateSource::Resident
                    )
                }
            ),
            Err(ReferenceBackendError::SnapshotTokenCountOutsideStep { token_count: 1, .. })
        ));
    }

    #[test]
    fn snapshot_that_was_never_saved_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    1,
                    vec![0, 1, 2],
                    2,
                    vec![11],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: vec![5]
                    }
                )
            ),
            Err(ReferenceBackendError::SnapshotKvPageNotSaved {
                snapshot_kv_page: 5
            })
        ));
    }

    #[test]
    fn snapshot_of_another_prefix_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        prefill_with_snapshot(&mut backend, 0, vec![0, 1, 2], vec![3, 7, 11], vec![5]);
        last_row(
            &mut backend,
            sequence(1, vec![3, 4], 0, vec![13, 17], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    1,
                    vec![3, 4, 6],
                    2,
                    vec![19],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: vec![5]
                    }
                )
            ),
            Err(ReferenceBackendError::SnapshotKvPageDoesNotMatchKvPrefix {
                snapshot_kv_page: 5
            })
        ));
    }

    #[test]
    fn snapshot_kv_page_holding_kv_cells_is_not_a_snapshot() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    1,
                    vec![0, 1, 2],
                    2,
                    vec![11],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: vec![0]
                    }
                )
            ),
            Err(ReferenceBackendError::SnapshotKvPageHoldsKvCells {
                snapshot_kv_page: 0
            })
        ));
    }

    #[test]
    fn kv_page_holding_a_snapshot_is_not_a_kv_prefix() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        prefill_with_snapshot(&mut backend, 0, vec![0, 1, 2], vec![3, 7, 11], vec![5]);

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    1,
                    vec![5, 6],
                    1,
                    vec![13],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: vec![5]
                    }
                )
            ),
            Err(ReferenceBackendError::KvPageHoldsRecurrentState { kv_page: 5 })
        ));
    }

    #[test]
    fn zeroed_state_after_a_kv_prefix_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                sequence(1, vec![0, 1, 2], 2, vec![11], RecurrentStateSource::Zeroed)
            ),
            Err(ReferenceBackendError::ZeroedStateWithNonEmptyKvPrefix {
                sequence_slot: 1,
                kv_prefix_token_count: 2,
            })
        ));
    }

    #[test]
    fn resident_state_of_another_prefix_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );
        last_row(
            &mut backend,
            sequence(1, vec![2, 3], 0, vec![11, 13], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                sequence(
                    0,
                    vec![2, 3, 4],
                    2,
                    vec![17],
                    RecurrentStateSource::Resident
                )
            ),
            Err(ReferenceBackendError::ResidentStateDoesNotMatchKvPrefix {
                sequence_slot: 0,
                recurrent_state_page: 100,
            })
        ));
    }

    #[test]
    fn sequence_slot_outside_the_profile_is_rejected_whatever_its_state_source() {
        assert_eq!(
            [RecurrentStateSource::Zeroed, RecurrentStateSource::Resident].map(
                |recurrent_state_source| matches!(
                    run(
                        &mut reference_backend(tiny_hybrid_transformer()),
                        sequence(7, vec![0], 0, vec![11], recurrent_state_source)
                    ),
                    Err(ReferenceBackendError::SequenceSlotOutsideProfile { sequence_slot: 7 })
                )
            ),
            [true, true]
        );
    }

    #[test]
    fn recurrent_state_page_count_other_than_the_profile_is_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_hybrid_transformer()),
                ScheduledSequence {
                    pages_source: SequencePagesSource::Assigned {
                        kv_pages: vec![0],
                        recurrent_state_pages: vec![100, 101],
                    },
                    ..sequence(0, vec![0], 0, vec![3], RecurrentStateSource::Zeroed)
                }
            ),
            Err(
                ReferenceBackendError::RecurrentStatePageCountDiffersFromProfile {
                    sequence_slot: 0,
                    assigned_page_count: 2,
                    profile_page_count: 1,
                }
            )
        ));
    }

    #[test]
    fn resident_state_page_holding_kv_cells_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                ScheduledSequence {
                    pages_source: SequencePagesSource::Assigned {
                        kv_pages: vec![0, 1, 2],
                        recurrent_state_pages: vec![1],
                    },
                    ..sequence(0, Vec::new(), 2, vec![11], RecurrentStateSource::Resident)
                }
            ),
            Err(ReferenceBackendError::RecurrentStatePageHoldsKvCells {
                sequence_slot: 0,
                recurrent_state_page: 1,
            })
        ));
    }

    #[test]
    fn resident_state_page_never_written_is_rejected() {
        let mut backend = reference_backend(tiny_hybrid_transformer());

        last_row(
            &mut backend,
            sequence(0, vec![0, 1], 0, vec![3, 7], RecurrentStateSource::Zeroed),
        );

        assert!(matches!(
            run(
                &mut backend,
                ScheduledSequence {
                    pages_source: SequencePagesSource::Assigned {
                        kv_pages: vec![0, 1, 2],
                        recurrent_state_pages: vec![9],
                    },
                    ..sequence(0, Vec::new(), 2, vec![11], RecurrentStateSource::Resident)
                }
            ),
            Err(ReferenceBackendError::RecurrentStatePageNeverWritten {
                sequence_slot: 0,
                recurrent_state_page: 9,
            })
        ));
    }

    #[test]
    fn model_with_recurrent_state_and_a_profile_without_state_pages_is_rejected() {
        assert!(matches!(
            reference_backend_of_profile(tiny_hybrid_transformer(), 0),
            Err(ReferenceBackendError::NoRecurrentStatePagesForStatefulModel)
        ));
    }

    #[test]
    fn model_without_recurrent_state_and_a_profile_with_state_pages_is_rejected() {
        assert!(matches!(
            reference_backend_of_profile(
                reference_transformer_of(tiny_full_attention_decoder()),
                1
            ),
            Err(
                ReferenceBackendError::RecurrentStatePagesForStatelessModel {
                    profile_page_count: 1
                }
            )
        ));
    }

    #[test]
    fn filtered_highest_vocabulary_logit_skips_disallowed_token_ids() {
        let vocabulary_token_ids = Arc::new(AllowedTokenIdSet::every_token_id_below(
            NonZeroU32::new(32).unwrap(),
        ));
        let mut unfiltered_backend = ReferenceBackend::new(
            tiny_hybrid_transformer(),
            backend_profile(1),
            Arc::clone(&vocabulary_token_ids),
        )
        .unwrap();
        let unfiltered_output = unfiltered_backend
            .run_step(&BackendStep {
                sequences: vec![ScheduledSequence {
                    readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                    ..sequence(0, vec![0, 1], 0, vec![3], RecurrentStateSource::Zeroed)
                }],
            })
            .unwrap();
        let top_token_id = unfiltered_output
            .sequences
            .first()
            .and_then(
                |SequenceReadoutOutput {
                     highest_vocabulary_logits,
                     ..
                 }| highest_vocabulary_logits.first().copied(),
            )
            .and_then(|highest| match highest {
                HighestLogit::Finite(TokenLogit { token_id, .. }) => Some(token_id),
                HighestLogit::NonFinite { .. } => None,
            })
            .unwrap();

        let mut filtered_backend = ReferenceBackend::new(
            tiny_hybrid_transformer(),
            backend_profile(1),
            vocabulary_token_ids,
        )
        .unwrap();
        let filtered_output = filtered_backend
            .run_step(&BackendStep {
                sequences: vec![ScheduledSequence {
                    readout: SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                        disallowed_token_ids: Arc::new(BTreeSet::from([top_token_id])),
                    },
                    ..sequence(0, vec![0, 1], 0, vec![3], RecurrentStateSource::Zeroed)
                }],
            })
            .unwrap();
        let filtered_token_id = filtered_output
            .sequences
            .first()
            .and_then(
                |SequenceReadoutOutput {
                     highest_vocabulary_logits,
                     ..
                 }| highest_vocabulary_logits.first().copied(),
            )
            .and_then(|highest| match highest {
                HighestLogit::Finite(TokenLogit { token_id, .. }) => Some(token_id),
                HighestLogit::NonFinite { .. } => None,
            })
            .unwrap();

        assert_ne!(filtered_token_id, top_token_id);
    }
}
