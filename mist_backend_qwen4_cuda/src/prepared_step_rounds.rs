use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use std::sync::Arc;

use mist_backend::backend_step::BackendStep;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;

use crate::prepared_round::PreparedRound;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_device_pools::Qwen4DevicePools;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::selected_readout_destination::SelectedReadoutDestination;
use crate::slot_fragment_binding::SlotFragmentBinding;
use crate::slot_preparation::SlotPreparation;
use crate::slot_resident_state::SlotResidentState;
use crate::snapshot_save_op::SnapshotSaveOp;

fn validate_recurrent_page_list(
    pages: &[u32],
    kv_pages_per_recurrent_state: usize,
    kv_page_count: u32,
) -> Result<u32, Qwen4CudaBackendError> {
    let valid = pages.len() == kv_pages_per_recurrent_state
        && pages.iter().all(|&page| page < kv_page_count);
    valid
        .then(|| pages.first().copied())
        .flatten()
        .ok_or(Qwen4CudaBackendError::InvalidStep {
            reason: "recurrent state page list violates unified pool count or page bounds",
        })
}

fn bind_slot_pages(
    sequence_slot: u32,
    pages_source: &SequencePagesSource,
    &Qwen4BackendCapacity {
        max_kv_pages_per_sequence,
        kv_page_count,
        ..
    }: &Qwen4BackendCapacity,
    kv_pages_per_recurrent_state: usize,
    SlotResidentState {
        kv_pages: slot_kv_pages,
        recurrent_state_pages: slot_recurrent_pages,
        ..
    }: &mut SlotResidentState,
) -> Result<Option<SlotFragmentBinding>, Qwen4CudaBackendError> {
    match pages_source {
        SequencePagesSource::Assigned {
            kv_pages,
            recurrent_state_pages,
        } => {
            let kv_valid = kv_pages.len() <= max_kv_pages_per_sequence.get() as usize
                && kv_pages.iter().all(|&page| page < kv_page_count.get());
            if !kv_valid {
                return Err(Qwen4CudaBackendError::InvalidStep {
                    reason: "assigned or resident KV pages violate capacity bounds",
                });
            }
            validate_recurrent_page_list(
                recurrent_state_pages,
                kv_pages_per_recurrent_state,
                kv_page_count.get(),
            )?;
            slot_kv_pages.clone_from(kv_pages);
            if *slot_recurrent_pages == *recurrent_state_pages {
                Ok(None)
            } else {
                slot_recurrent_pages.clone_from(recurrent_state_pages);
                Ok(Some(SlotFragmentBinding {
                    slot: sequence_slot,
                    recurrent_state_pages: recurrent_state_pages.clone(),
                }))
            }
        }
        SequencePagesSource::Resident => {
            if slot_kv_pages.is_empty()
                || slot_recurrent_pages.len() != kv_pages_per_recurrent_state
            {
                return Err(Qwen4CudaBackendError::InvalidStep {
                    reason: "assigned or resident KV pages violate capacity bounds",
                });
            }
            Ok(None)
        }
    }
}

fn validate_and_prepare_slot(
    ScheduledSequence {
        sequence_slot,
        pages_source,
        first_new_token_position,
        new_token_ids,
        recurrent_state_source,
        ..
    }: &ScheduledSequence,
    &Qwen4ModelDimensions {
        vocabulary_size,
        eos_token_id,
        ..
    }: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
    kv_pages_per_recurrent_state: usize,
    slot_states: &mut [SlotResidentState],
    snapshot_prev_two: &[[u32; 2]],
) -> Result<ValidatedSequenceSlot, Qwen4CudaBackendError> {
    let slot_idx = usize::try_from(*sequence_slot).unwrap_or(usize::MAX);
    let slot_ok = slot_idx < capacity.recurrent_state_slot_count.get() as usize;
    let tokens_ok = !new_token_ids.is_empty()
        && new_token_ids
            .iter()
            .all(|&token_id| token_id < vocabulary_size.get());

    if !slot_ok || !tokens_ok {
        return Err(Qwen4CudaBackendError::InvalidStep {
            reason: "sequence_slot out of range or new_token_ids empty/out of vocabulary",
        });
    }

    slot_states
        .get_mut(slot_idx)
        .ok_or(Qwen4CudaBackendError::InvalidStep {
            reason: "sequence_slot out of range",
        })
        .and_then(|slot_state| {
            bind_slot_pages(
                *sequence_slot,
                pages_source,
                capacity,
                kv_pages_per_recurrent_state,
                slot_state,
            )
            .and_then(|fragment_binding| {
                let SlotResidentState {
                    kv_pages: slot_kv_pages,
                    recurrent_state_pages: slot_recurrent_pages,
                    prev_two_tokens,
                } = slot_state;

                u32::try_from(new_token_ids.len())
                    .ok()
                    .and_then(|total_tokens| {
                        first_new_token_position
                            .checked_add(total_tokens)
                            .map(|last_position| (total_tokens, last_position))
                    })
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|(total_tokens, last_position)| {
                        let required_pages =
                            last_position.div_ceil(capacity.tokens_per_kv_page.get());
                        if (required_pages as usize) > slot_kv_pages.len() {
                            return Err(Qwen4CudaBackendError::InvalidStep {
                                reason: "assigned KV pages do not cover all token positions",
                            });
                        }

                        let preparation_result = match recurrent_state_source {
                            RecurrentStateSource::Zeroed => {
                                *prev_two_tokens = [eos_token_id, eos_token_id];
                                Ok(Some(SlotPreparation::Zero {
                                    slot: *sequence_slot,
                                    recurrent_state_pages: slot_recurrent_pages.clone(),
                                }))
                            }
                            RecurrentStateSource::Resident => Ok(None),
                            RecurrentStateSource::Snapshot { snapshot_kv_pages } => {
                                validate_recurrent_page_list(
                                    snapshot_kv_pages,
                                    kv_pages_per_recurrent_state,
                                    capacity.kv_page_count.get(),
                                )
                                .and_then(|key_page| {
                                    snapshot_prev_two.get(key_page as usize).copied().ok_or(
                                        Qwen4CudaBackendError::InvalidStep {
                                            reason: "snapshot key page out of bounds",
                                        },
                                    )
                                })
                                .map(|prev_two| {
                                    *prev_two_tokens = prev_two;
                                    Some(SlotPreparation::CopyFromSnapshot {
                                        destination_slot: *sequence_slot,
                                        destination_pages: slot_recurrent_pages.clone(),
                                        snapshot_pages: snapshot_kv_pages.clone(),
                                    })
                                })
                            }
                        };

                        preparation_result.map(|preparation| ValidatedSequenceSlot {
                            total_tokens,
                            last_position,
                            fragment_binding,
                            preparation,
                        })
                    })
            })
        })
}

fn collect_snapshot_cuts(
    saves: &[RecurrentStateSnapshotSave],
    first_new_token_position: u32,
    last_position: u32,
    &Qwen4BackendCapacity { kv_page_count, .. }: &Qwen4BackendCapacity,
    kv_pages_per_recurrent_state: usize,
    cut_points: &mut BTreeSet<u32>,
) -> Result<Vec<CutSnapshotSave>, Qwen4CudaBackendError> {
    let chunk_size = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
    saves
        .iter()
        .map(
            |RecurrentStateSnapshotSave {
                 token_count,
                 snapshot_kv_pages,
             }| {
                (*token_count > first_new_token_position
                    && *token_count <= last_position
                    && token_count.is_multiple_of(chunk_size))
                .then(|| token_count.saturating_sub(first_new_token_position))
                .ok_or(Qwen4CudaBackendError::InvalidStep {
                    reason: "snapshot save token_count out of sequence bounds or not chunk-aligned",
                })
                .and_then(|cut| {
                    validate_recurrent_page_list(
                        snapshot_kv_pages,
                        kv_pages_per_recurrent_state,
                        kv_page_count.get(),
                    )
                    .map(|_| {
                        cut_points.insert(cut);
                        CutSnapshotSave {
                            token_count: cut,
                            snapshot_pages: snapshot_kv_pages.clone(),
                        }
                    })
                })
            },
        )
        .collect()
}

fn insert_gdn_chunk_cuts(first_new_token_position: u32, cut_points: &mut BTreeSet<u32>) {
    let chunk_size = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
    let initial_cuts: Vec<u32> = cut_points.iter().copied().collect();
    let mut previous_cut = 0_u32;
    for cut in initial_cuts {
        let start_pos = first_new_token_position.saturating_add(previous_cut);
        let end_pos = first_new_token_position.saturating_add(cut);
        let end_rem = end_pos.checked_rem(chunk_size).unwrap_or(0);
        let last_chunk_start = end_pos.saturating_sub(end_rem);
        if !start_pos.is_multiple_of(chunk_size)
            && !end_pos.is_multiple_of(chunk_size)
            && last_chunk_start > start_pos
        {
            cut_points.insert(last_chunk_start.saturating_sub(first_new_token_position));
        }
        previous_cut = cut;
    }
}

fn segment_readout(readout: &SequenceReadout, is_last: bool) -> SequenceReadout {
    match readout {
        SequenceReadout::EveryNewTokenLogits => SequenceReadout::EveryNewTokenLogits,
        SequenceReadout::EveryNewTokenSpeculativeVerify { rows } if is_last => {
            SequenceReadout::EveryNewTokenSpeculativeVerify { rows: rows.clone() }
        }
        SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
            disallowed_token_ids,
        } if is_last => SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
            disallowed_token_ids: Arc::clone(disallowed_token_ids),
        },
        SequenceReadout::LastNewTokenHighestVocabularyLogit if is_last => {
            SequenceReadout::LastNewTokenHighestVocabularyLogit
        }
        SequenceReadout::LastNewTokenSampled {
            sampling,
            allowed_token_mask,
            disallowed_token_ids,
            sequence_position,
        } if is_last => SequenceReadout::LastNewTokenSampled {
            sampling: *sampling,
            allowed_token_mask: allowed_token_mask.as_ref().map(Arc::clone),
            disallowed_token_ids: Arc::clone(disallowed_token_ids),
            sequence_position: *sequence_position,
        },
        SequenceReadout::LastNewTokenLogits if is_last => SequenceReadout::LastNewTokenLogits,
        SequenceReadout::LastNewTokenSelectedLogits { token_ids } if is_last => {
            SequenceReadout::LastNewTokenSelectedLogits {
                token_ids: Arc::clone(token_ids),
            }
        }
        SequenceReadout::Nothing
        | SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
        | SequenceReadout::LastNewTokenFilteredArgmaxAndLogit { .. }
        | SequenceReadout::LastNewTokenHighestVocabularyLogit
        | SequenceReadout::LastNewTokenSampled { .. }
        | SequenceReadout::LastNewTokenLogits
        | SequenceReadout::LastNewTokenSelectedLogits { .. } => SequenceReadout::Nothing,
    }
}

fn split_sequence(
    step_sequence_index: usize,
    sequence: &ScheduledSequence,
    dimensions: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
    kv_pages_per_recurrent_state: usize,
    slot_states: &mut [SlotResidentState],
    snapshot_prev_two: &[[u32; 2]],
) -> Result<Vec<SequenceSubSegment>, Qwen4CudaBackendError> {
    let ValidatedSequenceSlot {
        total_tokens,
        last_position,
        mut fragment_binding,
        mut preparation,
    } = validate_and_prepare_slot(
        sequence,
        dimensions,
        capacity,
        kv_pages_per_recurrent_state,
        slot_states,
        snapshot_prev_two,
    )?;

    let mut cut_points = BTreeSet::from([total_tokens]);
    let saves_by_cut = collect_snapshot_cuts(
        &sequence.recurrent_state_snapshot_saves,
        sequence.first_new_token_position,
        last_position,
        capacity,
        kv_pages_per_recurrent_state,
        &mut cut_points,
    )?;
    if !matches!(
        sequence.readout,
        SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
    ) {
        insert_gdn_chunk_cuts(sequence.first_new_token_position, &mut cut_points);
    }

    let cuts: Vec<u32> = cut_points.into_iter().collect();
    let cut_count = cuts.len();
    let mut seg_start = 0_u32;
    cuts.iter()
        .enumerate()
        .map(|(seg_idx, &seg_end)| {
            let start_now = seg_start;
            seg_start = seg_end;
            let is_last = seg_idx.saturating_add(1) == cut_count;
            sequence
                .new_token_ids
                .get((start_now as usize)..(seg_end as usize))
                .ok_or(Qwen4CudaBackendError::InvalidStep {
                    reason: "segment slice out of bounds",
                })
                .map(|token_slice| {
                    let readout = segment_readout(&sequence.readout, is_last);
                    let segment_saves: Vec<Vec<u32>> = saves_by_cut
                        .iter()
                        .filter(|CutSnapshotSave { token_count, .. }| *token_count == seg_end)
                        .map(|CutSnapshotSave { snapshot_pages, .. }| snapshot_pages.clone())
                        .collect();
                    SequenceSubSegment {
                        step_sequence_index,
                        slot: sequence.sequence_slot,
                        first_position: sequence.first_new_token_position.saturating_add(start_now),
                        token_ids: token_slice.to_vec(),
                        readout,
                        fragment_binding: (seg_idx == 0).then(|| fragment_binding.take()).flatten(),
                        preparation: (seg_idx == 0).then(|| preparation.take()).flatten(),
                        snapshot_saves: segment_saves,
                    }
                })
        })
        .collect()
}

fn append_segment_chunks(
    RoundAccumulators {
        prefill_sequence_token_starts,
        conv_token_chunks,
        delta_rule_chunks,
        ..
    }: &mut RoundAccumulators,
    RoundSegmentPosition {
        local_seq_index,
        decode_sequence_count,
        has_prefill,
    }: RoundSegmentPosition,
    &SequenceSubSegment { first_position, .. }: &SequenceSubSegment,
    token_start: u32,
    seg_tokens: u32,
    chunk_seq_u32: u32,
) {
    if !has_prefill || local_seq_index >= decode_sequence_count {
        if has_prefill {
            let decode_seq_u32 = u32::try_from(decode_sequence_count).unwrap_or(0);
            prefill_sequence_token_starts.push(token_start.saturating_sub(decode_seq_u32));
        }
        for chunk in CausalConvolveChannels::token_chunks_of_segment(chunk_seq_u32, seg_tokens) {
            conv_token_chunks.extend_from_slice(&chunk.to_device_words());
        }
        for chunk in NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
            chunk_seq_u32,
            first_position,
            seg_tokens,
        ) {
            delta_rule_chunks.extend_from_slice(&chunk.to_device_words());
        }
    }
}

fn append_segment_snapshot_saves(
    SequenceSubSegment {
        slot,
        snapshot_saves: segment_snapshot_saves,
        ..
    }: &SequenceSubSegment,
    recurrent_state_pages: &[u32],
    prev_two_tokens: [u32; 2],
    snapshot_prev_two: &mut [[u32; 2]],
    snapshot_saves: &mut Vec<SnapshotSaveOp>,
) -> Result<(), Qwen4CudaBackendError> {
    segment_snapshot_saves
        .iter()
        .try_for_each(|snapshot_pages| {
            snapshot_pages
                .first()
                .copied()
                .and_then(|key_page| snapshot_prev_two.get_mut(key_page as usize))
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .map(|entry| {
                    *entry = prev_two_tokens;
                    snapshot_saves.push(SnapshotSaveOp {
                        source_slot: *slot,
                        source_pages: recurrent_state_pages.to_vec(),
                        snapshot_pages: snapshot_pages.clone(),
                    });
                })
        })
}

fn append_segment_to_round(
    acc: &mut RoundAccumulators,
    position: RoundSegmentPosition,
    segment: &SequenceSubSegment,
    vocabulary_size: NonZeroU32,
    ngram_hash: &Qwen4NgramHashParameters,
    slot_states: &mut [SlotResidentState],
    snapshot_prev_two: &mut [[u32; 2]],
) -> Result<(), Qwen4CudaBackendError> {
    if let Some(binding) = &segment.fragment_binding {
        acc.slot_fragment_bindings.push(binding.clone());
    }
    if let Some(prep) = &segment.preparation {
        acc.preparations.push(prep.clone());
    }

    let chunk_seq_index = if position.has_prefill {
        position
            .local_seq_index
            .saturating_sub(position.decode_sequence_count)
    } else {
        position.local_seq_index
    };

    u32::try_from(chunk_seq_index)
        .ok()
        .zip(u32::try_from(acc.token_ids.len()).ok())
        .zip(u32::try_from(segment.token_ids.len()).ok())
        .zip(u32::try_from(acc.page_tables.len()).ok())
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|(((chunk_seq_u32, token_start), seg_tokens), pt_offset)| {
            slot_states
                .get_mut(segment.slot as usize)
                .ok_or(Qwen4CudaBackendError::InvalidStep {
                    reason: "sequence_slot out of range",
                })
                .and_then(
                    |SlotResidentState {
                         kv_pages,
                         recurrent_state_pages,
                         prev_two_tokens,
                     }| {
                        acc.page_tables.extend_from_slice(kv_pages);
                        acc.sequence_slots.push(segment.slot);
                        acc.sequence_token_starts.push(token_start);
                        acc.sequence_token_counts.push(seg_tokens);
                        acc.sequence_past_lengths.push(segment.first_position);
                        acc.sequence_page_table_offsets.push(pt_offset);
                        acc.pre_round_prev_two_tokens.push(*prev_two_tokens);

                        let ple_start = acc.ple_row_ids.len();
                        acc.ple_row_ids.resize(
                            ple_start.saturating_add(segment.token_ids.len()),
                            [0; PLE_NGRAM_HEAD_COUNT],
                        );
                        acc.ple_row_ids
                            .get_mut(ple_start..)
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|ple_out| {
                                ngram_hash
                                    .hash_sequence_tokens(
                                        *prev_two_tokens,
                                        &segment.token_ids,
                                        ple_out,
                                    )
                                    .map_err(Qwen4CudaBackendError::NgramHash)
                            })
                            .and_then(|next_prev_two| {
                                *prev_two_tokens = next_prev_two;
                                append_segment_snapshot_saves(
                                    segment,
                                    recurrent_state_pages,
                                    *prev_two_tokens,
                                    snapshot_prev_two,
                                    &mut acc.snapshot_saves,
                                )
                                .and_then(|()| {
                                    for (offset, &token_id) in segment.token_ids.iter().enumerate()
                                    {
                                        let offset_u32 = u32::try_from(offset).unwrap_or(0);
                                        acc.token_ids.push(token_id);
                                        acc.token_slots.push(segment.slot);
                                        acc.token_positions.push(
                                            segment.first_position.saturating_add(offset_u32),
                                        );
                                        acc.token_page_table_offsets.push(pt_offset);
                                    }

                                    append_segment_chunks(
                                        acc,
                                        position,
                                        segment,
                                        token_start,
                                        seg_tokens,
                                        chunk_seq_u32,
                                    );
                                    acc.append_readout(
                                        segment,
                                        token_start,
                                        seg_tokens,
                                        vocabulary_size,
                                    )
                                })
                            })
                    },
                )
        })
}

fn round_decode_sequence_count(segments: &[&SequenceSubSegment]) -> usize {
    let any_deferred_verify = segments.iter().any(|SequenceSubSegment { readout, .. }| {
        matches!(
            readout,
            SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
        )
    });
    if any_deferred_verify {
        0
    } else {
        segments
            .iter()
            .take_while(|SequenceSubSegment { token_ids, .. }| token_ids.len() == 1)
            .count()
    }
}

fn validate_round_invariants(
    RoundAccumulators {
        readout_kind,
        readout_row_indices,
        selected_readout_row_indices,
        selected_logit_union_token_ids,
        token_ids,
        defer_history_commit,
        sequence_token_counts,
        ..
    }: &RoundAccumulators,
    vocabulary_size: NonZeroU32,
    &Qwen4BackendCapacity {
        max_tokens_per_step,
        logit_readout_row_capacity,
        ..
    }: &Qwen4BackendCapacity,
) -> Result<(), Qwen4CudaBackendError> {
    let readout_row_limit = max_tokens_per_step
        .get()
        .max(logit_readout_row_capacity.get()) as usize;
    let max_readouts = if *readout_kind == RoundReadoutKind::FullLogits {
        logit_readout_row_capacity.get() as usize
    } else {
        readout_row_limit
    };
    let selected_column_capacity =
        Qwen4DevicePools::selected_logit_column_capacity(vocabulary_size) as usize;
    let selected_within_budget = selected_readout_row_indices.len() <= readout_row_limit
        && selected_logit_union_token_ids.len() <= selected_column_capacity;
    let within_budget = token_ids.len() <= max_tokens_per_step.get() as usize
        && readout_row_indices.len() <= max_readouts
        && selected_within_budget;
    let verify_valid = !*defer_history_commit
        || (*readout_kind != RoundReadoutKind::FullLogits
            && selected_readout_row_indices.is_empty()
            && sequence_token_counts
                .iter()
                .all(|&count| count <= Qwen4DevicePools::max_verify_tokens_per_slot()));
    (within_budget && verify_valid)
        .then_some(())
        .ok_or(Qwen4CudaBackendError::InvalidStep {
            reason: "step token, readout, or speculative verify configuration exceeds backend invariants",
        })
}

fn build_prepared_round(
    segments: &[&SequenceSubSegment],
    vocabulary_size: NonZeroU32,
    capacity: &Qwen4BackendCapacity,
    ngram_hash: &Qwen4NgramHashParameters,
    slot_states: &mut [SlotResidentState],
    snapshot_prev_two: &mut [[u32; 2]],
) -> Result<PreparedRound, Qwen4CudaBackendError> {
    let mut acc = RoundAccumulators::with_sequence_capacity(segments.len());
    let decode_sequence_count = round_decode_sequence_count(segments);
    let has_prefill = decode_sequence_count < segments.len();
    let decode_sequence_count_u32 = u32::try_from(decode_sequence_count).unwrap_or(0);

    segments
        .iter()
        .enumerate()
        .try_for_each(|(local_seq_index, &segment)| {
            append_segment_to_round(
                &mut acc,
                RoundSegmentPosition {
                    local_seq_index,
                    decode_sequence_count,
                    has_prefill,
                },
                segment,
                vocabulary_size,
                ngram_hash,
                slot_states,
                snapshot_prev_two,
            )
        })
        .and_then(|()| validate_round_invariants(&acc, vocabulary_size, capacity))
        .and_then(|()| {
            if !acc.selected_logit_union_token_ids.is_empty() {
                let alignment = Qwen4DevicePools::selected_logit_column_alignment() as usize;
                let padded_len = acc
                    .selected_logit_union_token_ids
                    .len()
                    .div_ceil(alignment)
                    .saturating_mul(alignment);
                acc.selected_logit_union_token_ids.resize(padded_len, 0);
            }
            u32::try_from(acc.token_ids.len())
                .ok()
                .and_then(NonZeroU32::new)
                .zip(u32::try_from(segments.len()).ok().and_then(NonZeroU32::new))
                .zip(
                    u32::try_from(acc.conv_token_chunks.len() / 2)
                        .ok()
                        .and_then(NonZeroU32::new),
                )
                .zip(
                    u32::try_from(acc.delta_rule_chunks.len() / 2)
                        .ok()
                        .and_then(NonZeroU32::new),
                )
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .map(
                    |(
                        ((token_count, sequence_count), conv_chunk_count),
                        delta_rule_chunk_count,
                    )| {
                        PreparedRound {
                            slot_fragment_bindings: acc.slot_fragment_bindings,
                            preparations: acc.preparations,
                            snapshot_saves: acc.snapshot_saves,
                            token_count,
                            sequence_count,
                            decode_sequence_count: decode_sequence_count_u32,
                            conv_chunk_count,
                            delta_rule_chunk_count,
                            token_ids: acc.token_ids,
                            token_slots: acc.token_slots,
                            token_positions: acc.token_positions,
                            token_page_table_offsets: acc.token_page_table_offsets,
                            page_tables: acc.page_tables,
                            sequence_slots: acc.sequence_slots,
                            sequence_token_starts: acc.sequence_token_starts,
                            prefill_sequence_token_starts: acc.prefill_sequence_token_starts,
                            sequence_token_counts: acc.sequence_token_counts,
                            sequence_past_lengths: acc.sequence_past_lengths,
                            sequence_page_table_offsets: acc.sequence_page_table_offsets,
                            conv_token_chunks: acc.conv_token_chunks,
                            delta_rule_chunks: acc.delta_rule_chunks,
                            ple_row_ids: acc.ple_row_ids,
                            readout_row_indices: acc.readout_row_indices,
                            readout_destinations: acc.readout_destinations,
                            readout_kind: acc.readout_kind,
                            selected_readout_row_indices: acc.selected_readout_row_indices,
                            selected_readout_destinations: acc.selected_readout_destinations,
                            selected_logit_union_token_ids: acc.selected_logit_union_token_ids,
                            defer_history_commit: acc.defer_history_commit,
                            pre_round_prev_two_tokens: acc.pre_round_prev_two_tokens,
                        }
                    },
                )
        })
}

fn partition_step_segments(
    per_sequence_segments: &[Vec<SequenceSubSegment>],
) -> PartitionedStepSegments<'_> {
    let has_speculative_verify = per_sequence_segments.iter().any(|segments| {
        segments.iter().any(|SequenceSubSegment { readout, .. }| {
            matches!(
                readout,
                SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
            )
        })
    });
    if !has_speculative_verify {
        return PartitionedStepSegments {
            non_verify_sequences: per_sequence_segments.iter().map(Vec::as_slice).collect(),
            verify_segments: Vec::new(),
        };
    }
    let mut non_verify_sequences = Vec::new();
    let mut verify_segments = Vec::new();
    for segments in per_sequence_segments {
        match segments.as_slice() {
            [segment]
                if matches!(
                    segment.readout,
                    SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
                ) || (segment.token_ids.len() == 1
                    && !matches!(
                        segment.readout,
                        SequenceReadout::LastNewTokenLogits
                            | SequenceReadout::EveryNewTokenLogits
                            | SequenceReadout::LastNewTokenSelectedLogits { .. }
                    )) =>
            {
                verify_segments.push(segment);
            }
            other => {
                non_verify_sequences.push(other);
            }
        }
    }
    PartitionedStepSegments {
        non_verify_sequences,
        verify_segments,
    }
}

#[derive(Clone, Copy)]
struct RoundSegmentPosition {
    local_seq_index: usize,
    decode_sequence_count: usize,
    has_prefill: bool,
}

struct PartitionedStepSegments<'seg> {
    non_verify_sequences: Vec<&'seg [SequenceSubSegment]>,
    verify_segments: Vec<&'seg SequenceSubSegment>,
}

struct ValidatedSequenceSlot {
    total_tokens: u32,
    last_position: u32,
    fragment_binding: Option<SlotFragmentBinding>,
    preparation: Option<SlotPreparation>,
}

struct CutSnapshotSave {
    token_count: u32,
    snapshot_pages: Vec<u32>,
}

#[derive(Clone, Debug)]
struct SequenceSubSegment {
    step_sequence_index: usize,
    slot: u32,
    first_position: u32,
    token_ids: Vec<u32>,
    readout: SequenceReadout,
    fragment_binding: Option<SlotFragmentBinding>,
    preparation: Option<SlotPreparation>,
    snapshot_saves: Vec<Vec<u32>>,
}

struct RoundAccumulators {
    slot_fragment_bindings: Vec<SlotFragmentBinding>,
    preparations: Vec<SlotPreparation>,
    snapshot_saves: Vec<SnapshotSaveOp>,
    token_ids: Vec<u32>,
    token_slots: Vec<u32>,
    token_positions: Vec<u32>,
    token_page_table_offsets: Vec<u32>,
    page_tables: Vec<u32>,
    sequence_slots: Vec<u32>,
    sequence_token_starts: Vec<u32>,
    prefill_sequence_token_starts: Vec<u32>,
    sequence_token_counts: Vec<u32>,
    sequence_past_lengths: Vec<u32>,
    sequence_page_table_offsets: Vec<u32>,
    conv_token_chunks: Vec<u32>,
    delta_rule_chunks: Vec<u32>,
    ple_row_ids: Vec<[u64; PLE_NGRAM_HEAD_COUNT]>,
    readout_row_indices: Vec<u32>,
    readout_destinations: Vec<ReadoutDestination>,
    readout_kind: RoundReadoutKind,
    selected_readout_row_indices: Vec<u32>,
    selected_readout_destinations: Vec<SelectedReadoutDestination>,
    selected_logit_union_token_ids: Vec<u32>,
    selected_logit_union_positions: BTreeMap<u32, usize>,
    defer_history_commit: bool,
    pre_round_prev_two_tokens: Vec<[u32; 2]>,
}

impl RoundAccumulators {
    fn with_sequence_capacity(sequence_count: usize) -> Self {
        Self {
            slot_fragment_bindings: Vec::new(),
            preparations: Vec::new(),
            snapshot_saves: Vec::new(),
            token_ids: Vec::new(),
            token_slots: Vec::new(),
            token_positions: Vec::new(),
            token_page_table_offsets: Vec::new(),
            page_tables: Vec::new(),
            sequence_slots: Vec::with_capacity(sequence_count),
            sequence_token_starts: Vec::with_capacity(sequence_count),
            prefill_sequence_token_starts: Vec::with_capacity(sequence_count),
            sequence_token_counts: Vec::with_capacity(sequence_count),
            sequence_past_lengths: Vec::with_capacity(sequence_count),
            sequence_page_table_offsets: Vec::with_capacity(sequence_count),
            conv_token_chunks: Vec::new(),
            delta_rule_chunks: Vec::new(),
            ple_row_ids: Vec::new(),
            readout_row_indices: Vec::new(),
            readout_destinations: Vec::new(),
            readout_kind: RoundReadoutKind::None,
            selected_readout_row_indices: Vec::new(),
            selected_readout_destinations: Vec::new(),
            selected_logit_union_token_ids: Vec::new(),
            selected_logit_union_positions: BTreeMap::new(),
            defer_history_commit: false,
            pre_round_prev_two_tokens: Vec::with_capacity(sequence_count),
        }
    }

    fn append_readout(
        &mut self,
        SequenceSubSegment {
            step_sequence_index,
            readout,
            ..
        }: &SequenceSubSegment,
        token_start: u32,
        seg_tokens: u32,
        vocabulary_size: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let step_sequence_index = *step_sequence_index;
        let last_row = token_start.saturating_add(seg_tokens.saturating_sub(1));
        match readout {
            SequenceReadout::Nothing => {}
            SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                disallowed_token_ids,
            } => {
                if self.readout_kind != RoundReadoutKind::FullLogits {
                    self.readout_kind = RoundReadoutKind::GpuSampled;
                }
                self.readout_row_indices.push(last_row);
                self.readout_destinations.push(ReadoutDestination {
                    step_sequence_index,
                    target: ReadoutTarget::FilteredHighestLogit {
                        disallowed_token_ids: Arc::clone(disallowed_token_ids),
                    },
                });
            }
            SequenceReadout::LastNewTokenHighestVocabularyLogit => {
                if self.readout_kind == RoundReadoutKind::None {
                    self.readout_kind = RoundReadoutKind::HighestLogit;
                }
                self.readout_row_indices.push(last_row);
                self.readout_destinations.push(ReadoutDestination {
                    step_sequence_index,
                    target: ReadoutTarget::HighestLogit,
                });
            }
            SequenceReadout::EveryNewTokenSpeculativeVerify { rows } => {
                self.defer_history_commit = true;
                self.readout_kind = RoundReadoutKind::GpuSampled;
                for (offset, row) in rows.iter().enumerate() {
                    let offset_u32 = u32::try_from(offset).unwrap_or(0);
                    self.readout_row_indices
                        .push(token_start.saturating_add(offset_u32));
                    self.readout_destinations.push(ReadoutDestination {
                        step_sequence_index,
                        target: ReadoutTarget::SampledToken {
                            sampling: row.sampling,
                            allowed_token_mask: row.allowed_token_mask.as_ref().map(Arc::clone),
                            disallowed_token_ids: Arc::clone(&row.disallowed_token_ids),
                            sequence_position: row.sequence_position,
                            speculative_draft_token_id: row.draft_token_id,
                        },
                    });
                }
            }
            SequenceReadout::LastNewTokenSampled {
                sampling,
                allowed_token_mask,
                disallowed_token_ids,
                sequence_position,
            } => {
                if self.readout_kind != RoundReadoutKind::FullLogits {
                    self.readout_kind = RoundReadoutKind::GpuSampled;
                }
                self.readout_row_indices.push(last_row);
                self.readout_destinations.push(ReadoutDestination {
                    step_sequence_index,
                    target: ReadoutTarget::SampledToken {
                        sampling: *sampling,
                        allowed_token_mask: allowed_token_mask.as_ref().map(Arc::clone),
                        disallowed_token_ids: Arc::clone(disallowed_token_ids),
                        sequence_position: *sequence_position,
                        speculative_draft_token_id: None,
                    },
                });
            }
            SequenceReadout::LastNewTokenLogits => {
                self.readout_kind = RoundReadoutKind::FullLogits;
                self.readout_row_indices.push(last_row);
                self.readout_destinations.push(ReadoutDestination {
                    step_sequence_index,
                    target: ReadoutTarget::FullLogits,
                });
            }
            SequenceReadout::EveryNewTokenLogits => {
                self.readout_kind = RoundReadoutKind::FullLogits;
                for offset in 0..seg_tokens {
                    self.readout_row_indices
                        .push(token_start.saturating_add(offset));
                    self.readout_destinations.push(ReadoutDestination {
                        step_sequence_index,
                        target: ReadoutTarget::FullLogits,
                    });
                }
            }
            SequenceReadout::LastNewTokenSelectedLogits { token_ids } => {
                return self.append_selected_readout(
                    step_sequence_index,
                    token_ids,
                    last_row,
                    vocabulary_size,
                );
            }
        }
        Ok(())
    }

    fn append_selected_readout(
        &mut self,
        step_sequence_index: usize,
        token_ids: &Arc<[u32]>,
        last_row: u32,
        vocabulary_size: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let valid = !token_ids.is_empty()
            && token_ids
                .iter()
                .all(|&token_id| token_id < vocabulary_size.get());
        if !valid {
            return Err(Qwen4CudaBackendError::InvalidStep {
                reason: "selected readout token_ids empty or out of vocabulary",
            });
        }
        let mut union_column_indices = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids.iter() {
            let column = *self
                .selected_logit_union_positions
                .entry(token_id)
                .or_insert_with(|| {
                    let next_column = self.selected_logit_union_token_ids.len();
                    self.selected_logit_union_token_ids.push(token_id);
                    next_column
                });
            union_column_indices.push(column);
        }
        self.selected_readout_row_indices.push(last_row);
        self.selected_readout_destinations
            .push(SelectedReadoutDestination {
                step_sequence_index,
                token_ids: Arc::clone(token_ids),
                union_column_indices,
            });
        Ok(())
    }
}

/// Ordered sequence of executable sub-rounds planned from a [`BackendStep`].
#[derive(Debug)]
pub struct PreparedStepRounds {
    pub rounds: Vec<PreparedRound>,
}

impl PreparedStepRounds {
    /// Plans a [`BackendStep`] into zero or more sub-rounds, updating slot resident pages and PLE token histories.
    pub fn plan(
        BackendStep { sequences }: &BackendStep,
        dimensions: &Qwen4ModelDimensions,
        capacity: &Qwen4BackendCapacity,
        kv_pages_per_recurrent_state: usize,
        ngram_hash: &Qwen4NgramHashParameters,
        slot_states: &mut [SlotResidentState],
        snapshot_prev_two: &mut [[u32; 2]],
    ) -> Result<Self, Qwen4CudaBackendError> {
        if sequences.is_empty() {
            return Ok(Self { rounds: Vec::new() });
        }
        let mut working_slot_states = slot_states.to_vec();
        let mut working_snapshot_prev_two = snapshot_prev_two.to_vec();
        (sequences.len() <= capacity.max_sequences_per_step.get() as usize)
            .then_some(())
            .ok_or(Qwen4CudaBackendError::InvalidStep {
                reason: "sequence count exceeds max_sequences_per_step",
            })
            .and_then(|()| {
                sequences
                    .iter()
                    .enumerate()
                    .map(|(step_sequence_index, sequence)| {
                        split_sequence(
                            step_sequence_index,
                            sequence,
                            dimensions,
                            capacity,
                            kv_pages_per_recurrent_state,
                            &mut working_slot_states,
                            &working_snapshot_prev_two,
                        )
                    })
                    .collect::<Result<Vec<Vec<SequenceSubSegment>>, Qwen4CudaBackendError>>()
            })
            .and_then(|per_sequence_segments| {
                let PartitionedStepSegments {
                    non_verify_sequences,
                    mut verify_segments,
                } = partition_step_segments(&per_sequence_segments);
                let max_non_verify_rounds = non_verify_sequences
                    .iter()
                    .map(|segments| segments.len())
                    .max()
                    .unwrap_or(0);
                let mut rounds = Vec::with_capacity(
                    max_non_verify_rounds.saturating_add(usize::from(!verify_segments.is_empty())),
                );
                for round_index in 0..max_non_verify_rounds {
                    let mut active_segments: Vec<&SequenceSubSegment> = non_verify_sequences
                        .iter()
                        .filter_map(|segments| segments.get(round_index))
                        .collect();
                    active_segments
                        .sort_by_key(|SequenceSubSegment { token_ids, .. }| token_ids.len() > 1);
                    rounds.push(build_prepared_round(
                        &active_segments,
                        dimensions.vocabulary_size,
                        capacity,
                        ngram_hash,
                        &mut working_slot_states,
                        &mut working_snapshot_prev_two,
                    )?);
                }
                if !verify_segments.is_empty() {
                    verify_segments
                        .sort_by_key(|SequenceSubSegment { token_ids, .. }| token_ids.len() > 1);
                    rounds.push(build_prepared_round(
                        &verify_segments,
                        dimensions.vocabulary_size,
                        capacity,
                        ngram_hash,
                        &mut working_slot_states,
                        &mut working_snapshot_prev_two,
                    )?);
                }
                for (dst, src) in slot_states.iter_mut().zip(working_slot_states) {
                    *dst = src;
                }
                for (dst, src) in snapshot_prev_two.iter_mut().zip(working_snapshot_prev_two) {
                    *dst = src;
                }
                Ok(Self { rounds })
            })
    }
}
