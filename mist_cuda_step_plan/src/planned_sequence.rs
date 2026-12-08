use std::iter;
use std::num::NonZeroU32;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_cuda_memory_layout::cuda_kv_page_pool::CudaKvPagePool;

use crate::assigned_sequence_pages::AssignedSequencePages;
use crate::cuda_sequence_slot::CudaSequenceSlot;
use crate::cuda_sequence_slot_pages::CudaSequenceSlotPages;
use crate::cuda_sequence_slot_tables::CudaSequenceSlotTables;
use crate::cuda_sequence_slots::CudaSequenceSlots;
use crate::cuda_step_plan_error::CudaStepPlanError;
use crate::delta_rule_chunking::DeltaRuleChunking;
use crate::mid_segment_snapshot_save::MidSegmentSnapshotSave;
use crate::planned_sequence_pages::PlannedSequencePages;
use crate::readout_kind::ReadoutKind;
use crate::readout_request::ReadoutRequest;
use crate::segment_token::SegmentToken;
use crate::segmented_sequence::SegmentedSequence;
use crate::sequence_segment::SequenceSegment;
use crate::snapshot_save_at_offset::SnapshotSaveAtOffset;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedSequence<'step> {
    pub scheduled: &'step ScheduledSequence,
    pub sequence_slot_tables: &'step CudaSequenceSlotTables,
    pub recurrent_state_pages: &'step [u32],
    pub initial_saves: Vec<&'step RecurrentStateSnapshotSave>,
    pub segments: Vec<SequenceSegment<'step>>,
    pub readout_requests: Vec<ReadoutRequest>,
}

impl<'step> PlannedSequence<'step> {
    /// # Errors
    ///
    /// Returns the [`CudaStepPlanError`] of a sequence slot, KV page, token id, position, snapshot or readout the backend cannot serve.
    pub fn new(
        scheduled: &'step ScheduledSequence,
        kv_page_pool: &CudaKvPagePool,
        max_kv_pages_per_sequence: usize,
        CudaSequenceSlots { sequence_slots }: &'step CudaSequenceSlots,
        kv_pages_per_recurrent_state: usize,
        delta_rule_chunking: DeltaRuleChunking,
    ) -> Result<Self, CudaStepPlanError> {
        let sequence_slot_index = scheduled.sequence_slot;
        let outside_backend = CudaStepPlanError::SequenceSlotOutsideBackend {
            sequence_slot: sequence_slot_index,
            sequence_slot_count: sequence_slots.len(),
        };
        let CudaSequenceSlot { tables, pages } = usize::try_from(sequence_slot_index)
            .ok()
            .and_then(|sequence_slot| sequence_slots.get(sequence_slot))
            .ok_or(outside_backend)?;
        let PlannedSequencePages {
            kv_page_table_length,
            recurrent_state_pages,
        } = match &scheduled.pages_source {
            SequencePagesSource::Assigned {
                kv_pages,
                recurrent_state_pages,
            } => Self::checked_assigned_pages(
                sequence_slot_index,
                kv_pages,
                recurrent_state_pages,
                kv_page_pool,
                max_kv_pages_per_sequence,
                kv_pages_per_recurrent_state,
            )?,
            SequencePagesSource::Resident => match pages {
                CudaSequenceSlotPages::Assigned(AssignedSequencePages {
                    kv_page_table_length,
                    recurrent_state_pages,
                }) => PlannedSequencePages {
                    kv_page_table_length: *kv_page_table_length,
                    recurrent_state_pages,
                },
                CudaSequenceSlotPages::NotAssigned => {
                    return Err(CudaStepPlanError::SequencePagesNotResident {
                        sequence_slot: sequence_slot_index,
                    });
                }
            },
        };

        Self::ensure_each_snapshot_holds_one_recurrent_state(
            scheduled,
            kv_page_pool,
            kv_pages_per_recurrent_state,
        )?;

        u32::try_from(scheduled.new_token_ids.len())
            .ok()
            .ok_or(CudaStepPlanError::NewTokenCountExceedsU32 {
                sequence_slot: sequence_slot_index,
                new_token_count: scheduled.new_token_ids.len(),
            })
            .and_then(|new_token_count| {
                Self::planned(
                    scheduled,
                    tables,
                    PlannedSequencePages {
                        kv_page_table_length,
                        recurrent_state_pages,
                    },
                    new_token_count,
                    delta_rule_chunking,
                    kv_page_pool.tokens_per_kv_page,
                )
            })
    }

    fn planned(
        scheduled: &'step ScheduledSequence,
        sequence_slot_tables: &'step CudaSequenceSlotTables,
        PlannedSequencePages {
            kv_page_table_length,
            recurrent_state_pages,
        }: PlannedSequencePages<'step>,
        new_token_count: u32,
        delta_rule_chunking: DeltaRuleChunking,
        tokens_per_kv_page: NonZeroU32,
    ) -> Result<Self, CudaStepPlanError> {
        Self::tokens(scheduled)
            .and_then(|tokens| {
                tokens
                    .last()
                    .map_or(Ok(()), |&SegmentToken { position, .. }| {
                        Self::ensure_position_within_kv_page_table(
                            scheduled.sequence_slot,
                            kv_page_table_length,
                            position,
                            tokens_per_kv_page,
                        )
                    })
                    .map(|()| tokens)
            })
            .and_then(|tokens| {
                Self::readout_requests(scheduled, new_token_count).and_then(|readout_requests| {
                    Self::segments(scheduled, new_token_count, tokens, delta_rule_chunking).map(
                        |SegmentedSequence {
                             initial_saves,
                             segments,
                         }| Self {
                            scheduled,
                            sequence_slot_tables,
                            recurrent_state_pages,
                            initial_saves,
                            segments,
                            readout_requests,
                        },
                    )
                })
            })
    }

    fn checked_assigned_pages<'pages>(
        sequence_slot: u32,
        kv_pages: &[u32],
        recurrent_state_pages: &'pages [u32],
        &CudaKvPagePool { kv_page_count, .. }: &CudaKvPagePool,
        max_kv_pages_per_sequence: usize,
        kv_pages_per_recurrent_state: usize,
    ) -> Result<PlannedSequencePages<'pages>, CudaStepPlanError> {
        let kv_page_count = kv_page_count.get();

        if kv_pages.len() > max_kv_pages_per_sequence {
            return Err(
                CudaStepPlanError::KvPageTableLongerThanMaxKvPagesPerSequence {
                    sequence_slot,
                    kv_page_table_length: kv_pages.len(),
                    max_kv_pages_per_sequence,
                },
            );
        }

        if recurrent_state_pages.len() != kv_pages_per_recurrent_state {
            return Err(
                CudaStepPlanError::RecurrentStatePageCountDiffersFromLayout {
                    sequence_slot,
                    assigned_page_count: recurrent_state_pages.len(),
                    kv_pages_per_recurrent_state,
                },
            );
        }

        if let Some(&kv_page) = kv_pages.iter().find(|&&kv_page| kv_page >= kv_page_count) {
            return Err(CudaStepPlanError::KvPageOutsideCache {
                sequence_slot,
                kv_page,
                kv_page_count,
            });
        }

        recurrent_state_pages
            .iter()
            .find(|&&recurrent_state_page| recurrent_state_page >= kv_page_count)
            .map_or(
                Ok(PlannedSequencePages {
                    kv_page_table_length: kv_pages.len(),
                    recurrent_state_pages,
                }),
                |&recurrent_state_page| {
                    Err(CudaStepPlanError::RecurrentStatePageOutsideCache {
                        sequence_slot,
                        recurrent_state_page,
                        kv_page_count,
                    })
                },
            )
    }

    fn ensure_each_snapshot_holds_one_recurrent_state(
        ScheduledSequence {
            sequence_slot,
            recurrent_state_source,
            recurrent_state_snapshot_saves,
            ..
        }: &ScheduledSequence,
        &CudaKvPagePool { kv_page_count, .. }: &CudaKvPagePool,
        kv_pages_per_recurrent_state: usize,
    ) -> Result<(), CudaStepPlanError> {
        let resumed_snapshot = match recurrent_state_source {
            RecurrentStateSource::Snapshot { snapshot_kv_pages } => Some(snapshot_kv_pages),
            RecurrentStateSource::Zeroed | RecurrentStateSource::Resident => None,
        };

        resumed_snapshot
            .into_iter()
            .chain(recurrent_state_snapshot_saves.iter().map(
                |RecurrentStateSnapshotSave {
                     snapshot_kv_pages, ..
                 }| snapshot_kv_pages,
            ))
            .try_for_each(|snapshot_kv_pages| {
                if snapshot_kv_pages.len() != kv_pages_per_recurrent_state {
                    return Err(
                        CudaStepPlanError::SnapshotPageCountDiffersFromRecurrentState {
                            sequence_slot: *sequence_slot,
                            snapshot_kv_page_count: snapshot_kv_pages.len(),
                            kv_pages_per_recurrent_state,
                        },
                    );
                }

                snapshot_kv_pages
                    .iter()
                    .find(|&&snapshot_kv_page| snapshot_kv_page >= kv_page_count.get())
                    .map_or(Ok(()), |&snapshot_kv_page| {
                        Err(CudaStepPlanError::SnapshotKvPageOutsideCache {
                            sequence_slot: *sequence_slot,
                            snapshot_kv_page,
                            kv_page_count: kv_page_count.get(),
                        })
                    })
            })
    }

    fn ensure_position_within_kv_page_table(
        sequence_slot: u32,
        kv_page_table_length: usize,
        position: u32,
        tokens_per_kv_page: NonZeroU32,
    ) -> Result<(), CudaStepPlanError> {
        usize::try_from(position / tokens_per_kv_page)
            .map_err(CudaStepPlanError::KvPageTableIndexExceedsUsize)
            .and_then(|page_table_index| {
                (page_table_index < kv_page_table_length)
                    .then_some(())
                    .ok_or(CudaStepPlanError::KvPageTableTooShort {
                        sequence_slot,
                        kv_page_table_length,
                        position,
                    })
            })
    }

    fn mid_segment_saves_in_token_order(
        offset_saves: &[SnapshotSaveAtOffset<'step>],
        segment_first_new_token_offset: u32,
        segment_end_new_token_offset: u32,
    ) -> Vec<MidSegmentSnapshotSave<'step>> {
        let mut mid_segment_saves: Vec<MidSegmentSnapshotSave<'step>> = offset_saves
            .iter()
            .filter_map(
                |&SnapshotSaveAtOffset {
                     new_token_offset,
                     save,
                 }| {
                    new_token_offset
                        .checked_sub(segment_first_new_token_offset)
                        .filter(|&snapshot_token_count_in_segment| {
                            snapshot_token_count_in_segment > 0
                                && new_token_offset < segment_end_new_token_offset
                        })
                        .map(|snapshot_token_count_in_segment| MidSegmentSnapshotSave {
                            snapshot_token_count_in_segment,
                            snapshot_save: save,
                        })
                },
            )
            .collect();

        mid_segment_saves.sort_by_key(
            |&MidSegmentSnapshotSave {
                 snapshot_token_count_in_segment,
                 ..
             }| snapshot_token_count_in_segment,
        );

        mid_segment_saves
    }

    fn readout_requests(
        ScheduledSequence {
            sequence_slot,
            readout,
            ..
        }: &ScheduledSequence,
        new_token_count: u32,
    ) -> Result<Vec<ReadoutRequest>, CudaStepPlanError> {
        let logits = |new_token_offset| ReadoutRequest {
            new_token_offset,
            kind: ReadoutKind::Logits,
        };

        match readout {
            SequenceReadout::EveryNewTokenLogits => Ok((0..new_token_count).map(logits).collect()),
            SequenceReadout::FinalHiddenStates { new_token_offsets } => new_token_offsets
                .iter()
                .map(|&new_token_offset| {
                    (new_token_offset < new_token_count)
                        .then_some(ReadoutRequest {
                            new_token_offset,
                            kind: ReadoutKind::FinalHiddenState,
                        })
                        .ok_or(CudaStepPlanError::NewTokenOffsetOutsideNewTokens {
                            sequence_slot: *sequence_slot,
                            new_token_offset,
                            new_token_count,
                        })
                })
                .collect(),
            SequenceReadout::LastNewTokenHighestVocabularyLogit => Ok(new_token_count
                .checked_sub(1)
                .map(|new_token_offset| ReadoutRequest {
                    new_token_offset,
                    kind: ReadoutKind::HighestVocabularyLogit,
                })
                .into_iter()
                .collect()),
            SequenceReadout::LastNewTokenLogits => Ok(new_token_count
                .checked_sub(1)
                .map(logits)
                .into_iter()
                .collect()),
            SequenceReadout::Nothing => Ok(Vec::new()),
        }
    }

    fn saves_at_new_token_offset(
        offset_saves: &[SnapshotSaveAtOffset<'step>],
        new_token_offset: u32,
    ) -> Vec<&'step RecurrentStateSnapshotSave> {
        offset_saves
            .iter()
            .filter(
                |&&SnapshotSaveAtOffset {
                     new_token_offset: save_offset,
                     ..
                 }| save_offset == new_token_offset,
            )
            .map(|&SnapshotSaveAtOffset { save, .. }| save)
            .collect()
    }

    fn segments(
        ScheduledSequence {
            sequence_slot,
            first_new_token_position,
            recurrent_state_snapshot_saves,
            ..
        }: &'step ScheduledSequence,
        new_token_count: u32,
        tokens: Vec<SegmentToken>,
        delta_rule_chunking: DeltaRuleChunking,
    ) -> Result<SegmentedSequence<'step>, CudaStepPlanError> {
        recurrent_state_snapshot_saves
            .iter()
            .map(|save| {
                save.token_count
                    .checked_sub(*first_new_token_position)
                    .filter(|&new_token_offset| new_token_offset <= new_token_count)
                    .map(|new_token_offset| SnapshotSaveAtOffset {
                        new_token_offset,
                        save,
                    })
                    .ok_or(CudaStepPlanError::SnapshotTokenCountOutsideStep {
                        sequence_slot: *sequence_slot,
                        snapshot_token_count: save.token_count,
                        first_new_token_position: *first_new_token_position,
                        new_token_count,
                    })
            })
            .collect::<Result<Vec<SnapshotSaveAtOffset<'step>>, CudaStepPlanError>>()
            .and_then(|offset_saves| {
                let segment_ends = delta_rule_chunking.segment_ends_split_at_last_chunk_starts(
                    *first_new_token_position,
                    offset_saves
                        .iter()
                        .filter(|&&SnapshotSaveAtOffset { save, .. }| {
                            !delta_rule_chunking.allows_mid_segment_snapshot_at(save.token_count)
                        })
                        .map(
                            |&SnapshotSaveAtOffset {
                                 new_token_offset, ..
                             }| new_token_offset,
                        )
                        .chain([new_token_count])
                        .filter(|&new_token_offset| new_token_offset > 0)
                        .collect(),
                );
                let mut remaining_tokens = tokens.into_iter().peekable();
                let mut segment_start = 0;

                segment_ends
                    .into_iter()
                    .map(|segment_end| {
                        let first_new_token_offset = segment_start;

                        segment_end
                            .checked_sub(first_new_token_offset)
                            .and_then(NonZeroU32::new)
                            .map(|token_count| {
                                segment_start = segment_end;

                                SequenceSegment {
                                    first_new_token_offset,
                                    token_count,
                                    tokens: iter::from_fn(|| {
                                        remaining_tokens.next_if(
                                            |&SegmentToken {
                                                 new_token_offset, ..
                                             }| {
                                                new_token_offset < segment_end
                                            },
                                        )
                                    })
                                    .collect(),
                                    end_of_segment_saves: Self::saves_at_new_token_offset(
                                        &offset_saves,
                                        segment_end,
                                    ),
                                    mid_segment_saves: Self::mid_segment_saves_in_token_order(
                                        &offset_saves,
                                        first_new_token_offset,
                                        segment_end,
                                    ),
                                }
                            })
                            .ok_or(CudaStepPlanError::SequenceSegmentWithoutTokens {
                                sequence_slot: *sequence_slot,
                                first_new_token_offset,
                                segment_end,
                            })
                    })
                    .collect::<Result<Vec<SequenceSegment<'step>>, CudaStepPlanError>>()
                    .map(|segments| SegmentedSequence {
                        initial_saves: Self::saves_at_new_token_offset(&offset_saves, 0),
                        segments,
                    })
            })
    }

    fn tokens(
        ScheduledSequence {
            sequence_slot,
            first_new_token_position,
            new_token_ids,
            ..
        }: &ScheduledSequence,
    ) -> Result<Vec<SegmentToken>, CudaStepPlanError> {
        new_token_ids
            .iter()
            .zip(0_u32..)
            .map(|(&token_id, new_token_offset)| {
                first_new_token_position
                    .checked_add(new_token_offset)
                    .ok_or(CudaStepPlanError::TokenPositionExceedsU32 {
                        sequence_slot: *sequence_slot,
                        first_new_token_position: *first_new_token_position,
                    })
                    .map(|position| SegmentToken {
                        new_token_offset,
                        token_id,
                        position,
                    })
            })
            .collect()
    }
}
