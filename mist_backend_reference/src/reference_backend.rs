use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::kv_page_table_source::KvPageTableSource;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_reference_transformer::reference_transformer::ReferenceTransformer;
use mist_token_sampler::highest_logit::HighestLogit;

use crate::kv_cell_location::KvCellLocation;
use crate::reference_backend_error::ReferenceBackendError;
use crate::reference_hidden_state_readout::ReferenceHiddenStateReadout;
use crate::reference_kv_page_table::ReferenceKvPageTable;
use crate::reference_page::ReferencePage;
use crate::reference_state_slot::ReferenceStateSlot;

#[derive(Debug)]
pub struct ReferenceBackend {
    transformer: ReferenceTransformer,
    hidden_state_readout: ReferenceHiddenStateReadout,
    profile: BackendProfile,
    state_slots: BTreeMap<u32, ReferenceStateSlot>,
    pages: BTreeMap<u32, ReferencePage>,
    forwarded_token_count: usize,
    embedding_row_count: u32,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
}

impl ReferenceBackend {
    /// # Errors
    ///
    /// Returns [`ReferenceBackendError::StateSlotCountExceedsU32`] or [`ReferenceBackendError::EmbeddingRowCountExceedsU32`] when the profile's state slots or the model's embedding rows cannot be numbered.
    pub fn new(
        transformer: ReferenceTransformer,
        profile: BackendProfile,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Result<Self, ReferenceBackendError> {
        u32::try_from(transformer.embedding_row_count())
            .map_err(ReferenceBackendError::EmbeddingRowCountExceedsU32)
            .and_then(|embedding_row_count| {
                u32::try_from(profile.state_slot_count)
                    .map(|state_slot_count| Self {
                        transformer,
                        hidden_state_readout: ReferenceHiddenStateReadout::FinalHiddenStates,
                        profile,
                        state_slots: (0..state_slot_count)
                            .map(|state_slot| {
                                (
                                    state_slot,
                                    ReferenceStateSlot {
                                        token_ids: Vec::new(),
                                        kv_page_table: ReferenceKvPageTable::NotAssigned,
                                    },
                                )
                            })
                            .collect(),
                        pages: BTreeMap::new(),
                        forwarded_token_count: 0,
                        embedding_row_count,
                        vocabulary_token_ids,
                    })
                    .map_err(ReferenceBackendError::StateSlotCountExceedsU32)
            })
    }

    #[must_use]
    pub fn with_hidden_state_readout(
        self,
        hidden_state_readout: ReferenceHiddenStateReadout,
    ) -> Self {
        Self {
            hidden_state_readout,
            ..self
        }
    }

    #[must_use]
    pub const fn forwarded_token_count(&self) -> usize {
        self.forwarded_token_count
    }

    fn check_recurrent_state_source(
        transformer: &ReferenceTransformer,
        pages: &BTreeMap<u32, ReferencePage>,
        state_slot: u32,
        resident_token_ids: &[u32],
        recurrent_state_source: &RecurrentStateSource,
        kv_prefix_token_ids: &[u32],
    ) -> Result<(), ReferenceBackendError> {
        match recurrent_state_source {
            RecurrentStateSource::Zeroed => {
                if kv_prefix_token_ids.is_empty() {
                    Ok(())
                } else {
                    Err(ReferenceBackendError::ZeroedStateWithNonEmptyKvPrefix {
                        state_slot,
                        kv_prefix_token_count: kv_prefix_token_ids.len(),
                    })
                }
            }
            RecurrentStateSource::Resident => {
                if resident_token_ids == kv_prefix_token_ids {
                    Ok(())
                } else {
                    Err(ReferenceBackendError::ResidentStateDoesNotMatchKvPrefix { state_slot })
                }
            }
            RecurrentStateSource::Snapshot { snapshot_kv_pages } => {
                if snapshot_kv_pages.is_empty() && transformer.carries_recurrent_state() {
                    return Err(ReferenceBackendError::SnapshotHoldingNoPages { state_slot });
                }

                snapshot_kv_pages.iter().try_for_each(|&snapshot_kv_page| {
                    match pages.get(&snapshot_kv_page) {
                        Some(ReferencePage::RecurrentState { token_ids }) => {
                            if token_ids == kv_prefix_token_ids {
                                Ok(())
                            } else {
                                Err(ReferenceBackendError::SnapshotKvPageDoesNotMatchKvPrefix {
                                    snapshot_kv_page,
                                })
                            }
                        }
                        Some(ReferencePage::KvCells { .. }) => {
                            Err(ReferenceBackendError::SnapshotKvPageHoldsKvCells {
                                snapshot_kv_page,
                            })
                        }
                        None => {
                            Err(ReferenceBackendError::SnapshotKvPageNotSaved { snapshot_kv_page })
                        }
                    }
                })
            }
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
        hidden_state_readout: &ReferenceHiddenStateReadout,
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
            SequenceReadout::LastNewTokenHighestVocabularyLogit => last_new_token_logits()
                .map(|logits| {
                    HighestLogit::of_logits(logits, |token_id| {
                        vocabulary_token_ids.contains(token_id)
                    })
                    .map_err(ReferenceBackendError::HighestVocabularyLogitNotFound)
                })
                .collect::<Result<Vec<HighestLogit>, ReferenceBackendError>>()
                .map(|highest_vocabulary_logits| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits,
                }),
            SequenceReadout::LastNewTokenLogits => {
                Ok(Self::vectors_output(last_new_token_logits().collect()))
            }
            SequenceReadout::Nothing => Ok(Self::vectors_output(Vec::new())),
            SequenceReadout::EveryNewTokenLogits => Ok(Self::vectors_output(
                new_final_hidden_states
                    .iter()
                    .map(|final_hidden_state| {
                        transformer.logits_of_final_hidden_state(final_hidden_state)
                    })
                    .collect(),
            )),
            SequenceReadout::FinalHiddenStates { new_token_offsets } => new_token_offsets
                .iter()
                .map(|&new_token_offset| {
                    usize::try_from(new_token_offset)
                        .map_err(ReferenceBackendError::PositionExceedsUsize)
                        .and_then(|row_index| {
                            new_final_hidden_states.get(row_index).ok_or(
                                ReferenceBackendError::NewTokenOffsetOutsideNewTokens {
                                    new_token_offset,
                                    new_token_count: new_final_hidden_states.len(),
                                },
                            )
                        })
                        .and_then(|final_hidden_state| match hidden_state_readout {
                            ReferenceHiddenStateReadout::FinalHiddenStates => {
                                Ok(final_hidden_state.clone())
                            }
                            ReferenceHiddenStateReadout::Program(readout_program) => {
                                readout_program
                                    .execute(final_hidden_state)
                                    .map_err(ReferenceBackendError::ReadoutProgramNotExecuted)
                            }
                        })
                })
                .collect::<Result<Vec<Vec<f64>>, ReferenceBackendError>>()
                .map(Self::vectors_output),
        }
    }

    fn run_sequence(
        &mut self,
        ScheduledSequence {
            state_slot,
            kv_page_table_source,
            first_new_token_position,
            new_token_ids,
            readout,
            recurrent_state_source,
            recurrent_state_snapshot_saves,
        }: &ScheduledSequence,
    ) -> Result<SequenceReadoutOutput, ReferenceBackendError> {
        let Self {
            transformer,
            hidden_state_readout,
            profile,
            state_slots,
            pages,
            forwarded_token_count,
            vocabulary_token_ids,
            ..
        } = self;
        let tokens_per_kv_page = profile.tokens_per_kv_page;
        let ReferenceStateSlot {
            token_ids: resident_token_ids,
            kv_page_table,
        } = state_slots.get_mut(state_slot).ok_or(
            ReferenceBackendError::StateSlotOutsideProfile {
                state_slot: *state_slot,
            },
        )?;

        match kv_page_table_source {
            KvPageTableSource::Assigned { kv_pages } => {
                *kv_page_table = ReferenceKvPageTable::Assigned {
                    kv_pages: kv_pages.clone(),
                };
            }
            KvPageTableSource::Resident => {}
        }

        let ReferenceKvPageTable::Assigned { kv_pages } = kv_page_table else {
            return Err(ReferenceBackendError::KvPageTableNotResident {
                state_slot: *state_slot,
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
            *state_slot,
            resident_token_ids,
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

        let new_final_hidden_states = transformer
            .final_hidden_states(&tokens)
            .map_err(ReferenceBackendError::ReferenceTransformer)?
            .split_off(held_token_count);

        *resident_token_ids = tokens;

        Self::readout_output(
            transformer,
            hidden_state_readout,
            vocabulary_token_ids,
            readout,
            &new_final_hidden_states,
        )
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

    const fn vectors_output(vectors: Vec<Vec<f64>>) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors,
            highest_vocabulary_logits: Vec::new(),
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

    fn embedding_row_count(&self) -> u32 {
        self.embedding_row_count
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        sequences
            .iter()
            .map(|sequence| self.run_sequence(sequence))
            .collect::<Result<Vec<SequenceReadoutOutput>, ReferenceBackendError>>()
            .map(|sequences| BackendStepOutput { sequences })
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::backend::Backend;
    use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
    use mist_backend::backend_profile::BackendProfile;
    use mist_backend::backend_step::BackendStep;
    use mist_backend::backend_step_output::BackendStepOutput;
    use mist_backend::kv_page_table_source::KvPageTableSource;
    use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
    use mist_backend::recurrent_state_source::RecurrentStateSource;
    use mist_backend::scheduled_sequence::ScheduledSequence;
    use mist_backend::sequence_readout::SequenceReadout;
    use mist_reference_model_qwen3::qwen3_reference_model::Qwen3ReferenceModel;
    use mist_reference_model_qwen3_5::qwen3_5_reference_model::Qwen3_5ReferenceModel;
    use mist_reference_transformer::reference_transformer::ReferenceTransformer;

    use super::ReferenceBackend;
    use crate::reference_backend_error::ReferenceBackendError;

    fn reference_backend(transformer: ReferenceTransformer) -> ReferenceBackend {
        ReferenceBackend::new(
            transformer,
            BackendProfile {
                tokens_per_kv_page: NonZeroU64::MIN,
                max_kv_pages_per_sequence: 1,
                step_token_budget: NonZeroU64::MIN,
                state_slot_count: 2,
                memory_footprint: BackendMemoryFootprint {
                    weights_and_workspace_bytes: 0,
                    graph_pool_bytes: 0,
                    bytes_per_kv_page: NonZeroU64::MIN,
                    bytes_per_state_slot: 1,
                },
            },
            Arc::new(AllowedTokenIdSet {
                bit_words: Vec::new(),
            }),
        )
        .unwrap()
    }

    fn tiny_qwen3_5_transformer() -> ReferenceTransformer {
        Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
            .unwrap()
            .transformer
    }

    fn sequence(
        state_slot: u32,
        kv_page_table: Vec<u32>,
        first_new_token_position: u32,
        new_token_ids: Vec<u32>,
        recurrent_state_source: RecurrentStateSource,
    ) -> ScheduledSequence {
        ScheduledSequence {
            state_slot,
            kv_page_table_source: KvPageTableSource::Assigned {
                kv_pages: kv_page_table,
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
                    kv_page_table_source: KvPageTableSource::Resident,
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
        state_slot: u32,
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
                    state_slot,
                    kv_page_table,
                    0,
                    new_token_ids,
                    RecurrentStateSource::Zeroed,
                )
            },
        );
    }

    fn whole_sequence_logits(token_ids: &[u32]) -> Vec<Vec<f64>> {
        tiny_qwen3_5_transformer()
            .logits_per_position(token_ids)
            .unwrap()
    }

    #[test]
    fn decode_after_prefill_matches_one_pass_over_the_whole_sequence() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
            reference_backend(tiny_qwen3_5_transformer())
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
    fn final_hidden_states_are_read_at_the_requested_new_token_offsets() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

        backend
            .run_step(&step(0, vec![3, 7], SequenceReadout::Nothing))
            .unwrap();

        assert_eq!(
            backend
                .run_step(&step(
                    2,
                    vec![11, 13, 17],
                    SequenceReadout::FinalHiddenStates {
                        new_token_offsets: vec![2, 0]
                    }
                ))
                .unwrap()
                .sequences
                .first()
                .unwrap()
                .vectors,
            {
                let final_hidden_states = tiny_qwen3_5_transformer()
                    .final_hidden_states(&[3, 7, 11, 13, 17])
                    .unwrap();

                [4, 2].map(|position| final_hidden_states.get(position).unwrap().clone())
            }
        );
    }

    #[test]
    fn final_hidden_state_offset_past_the_new_tokens_is_rejected() {
        assert!(matches!(
            reference_backend(tiny_qwen3_5_transformer()).run_step(&step(
                0,
                vec![3, 7],
                SequenceReadout::FinalHiddenStates {
                    new_token_offsets: vec![2]
                }
            )),
            Err(ReferenceBackendError::NewTokenOffsetOutsideNewTokens {
                new_token_offset: 2,
                new_token_count: 2,
            })
        ));
    }

    #[test]
    fn empty_state_source_resets_the_state_slot() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
                &mut reference_backend(tiny_qwen3_5_transformer()),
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
    fn resident_kv_page_table_of_a_state_slot_never_assigned_one_is_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_qwen3_5_transformer()),
                ScheduledSequence {
                    kv_page_table_source: KvPageTableSource::Resident,
                    ..sequence(0, Vec::new(), 0, vec![3], RecurrentStateSource::Zeroed)
                }
            ),
            Err(ReferenceBackendError::KvPageTableNotResident { state_slot: 0 })
        ));
    }

    #[test]
    fn kv_page_table_shorter_than_the_sequence_is_rejected() {
        assert!(matches!(
            run(
                &mut reference_backend(tiny_qwen3_5_transformer()),
                sequence(0, vec![0], 0, vec![3, 7], RecurrentStateSource::Zeroed)
            ),
            Err(ReferenceBackendError::KvPageTableTooShort {
                position: 1,
                kv_page_count: 1,
            })
        ));
    }

    #[test]
    fn snapshot_resumes_another_state_slot_after_its_saved_tokens() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let transformer = Qwen3ReferenceModel::load_tiny_synthetic_shard()
            .unwrap()
            .transformer;
        let mut backend = reference_backend(transformer.clone());

        prefill_with_snapshot(&mut backend, 0, vec![0, 1, 2], vec![3, 7, 11], Vec::new());
        prefill_with_snapshot(&mut backend, 1, vec![3, 4, 5], vec![13, 17, 19], Vec::new());

        assert_eq!(
            last_row(
                &mut backend,
                sequence(
                    0,
                    vec![0, 1, 6],
                    2,
                    vec![23],
                    RecurrentStateSource::Snapshot {
                        snapshot_kv_pages: Vec::new()
                    }
                )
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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
            Err(ReferenceBackendError::SnapshotHoldingNoPages { state_slot: 1 })
        ));
    }

    #[test]
    fn snapshot_token_count_before_the_new_tokens_is_rejected() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
                state_slot: 1,
                kv_prefix_token_count: 2,
            })
        ));
    }

    #[test]
    fn resident_state_of_another_prefix_is_rejected() {
        let mut backend = reference_backend(tiny_qwen3_5_transformer());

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
            Err(ReferenceBackendError::ResidentStateDoesNotMatchKvPrefix { state_slot: 0 })
        ));
    }

    #[test]
    fn state_slot_outside_the_profile_is_rejected_whatever_its_state_source() {
        assert_eq!(
            [RecurrentStateSource::Zeroed, RecurrentStateSource::Resident].map(
                |recurrent_state_source| matches!(
                    run(
                        &mut reference_backend(tiny_qwen3_5_transformer()),
                        sequence(7, vec![0], 0, vec![11], recurrent_state_source)
                    ),
                    Err(ReferenceBackendError::StateSlotOutsideProfile { state_slot: 7 })
                )
            ),
            [true, true]
        );
    }
}
