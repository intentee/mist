use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::iter;

use mist_backend::kv_page_table_source::KvPageTableSource;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;

use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_state_slot::CudaStateSlot;
use crate::cuda_state_slot_regions::CudaStateSlotRegions;
use crate::readout_kind::ReadoutKind;
use crate::readout_request::ReadoutRequest;
use crate::segment_token::SegmentToken;
use crate::segmented_sequence::SegmentedSequence;
use crate::sequence_segment::SequenceSegment;
use crate::snapshot_save_at_offset::SnapshotSaveAtOffset;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedSequence<'step> {
    pub scheduled: &'step ScheduledSequence,
    pub state_slot: &'step CudaStateSlot,
    pub initial_saves: Vec<&'step RecurrentStateSnapshotSave>,
    pub segments: Vec<SequenceSegment<'step>>,
    pub readout_requests: Vec<ReadoutRequest>,
}

impl<'step> PlannedSequence<'step> {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a state slot, KV page, token id, position, snapshot or readout the backend cannot serve.
    pub fn new(
        scheduled: &'step ScheduledSequence,
        cache_capacity: CudaCacheCapacity,
        max_kv_pages_per_sequence: usize,
        CudaStateSlotRegions { state_slots, .. }: &'step CudaStateSlotRegions,
        resident_kv_page_table_lengths: &'step BTreeMap<u32, usize>,
    ) -> Result<Self, CudaBackendError> {
        let state_slot_index = scheduled.state_slot;
        let state_slot_count = cache_capacity.state_slots.get();

        state_slots
            .get(&state_slot_index)
            .ok_or(CudaBackendError::StateSlotOutsideBackend {
                state_slot: state_slot_index,
                state_slot_count,
            })
            .and_then(|state_slot| {
                match &scheduled.kv_page_table_source {
                    KvPageTableSource::Assigned { kv_pages } => {
                        Self::checked_assigned_kv_page_table_length(
                            state_slot_index,
                            kv_pages,
                            cache_capacity,
                            max_kv_pages_per_sequence,
                        )
                    }
                    KvPageTableSource::Resident => resident_kv_page_table_lengths
                        .get(&state_slot_index)
                        .copied()
                        .ok_or(CudaBackendError::KvPageTableNotResident {
                            state_slot: state_slot_index,
                        }),
                }
                .and_then(|kv_page_table_length| {
                    u32::try_from(scheduled.new_token_ids.len())
                        .map_err(CudaBackendError::NewTokenCountExceedsU32)
                        .and_then(|new_token_count| {
                            Self::planned(
                                scheduled,
                                state_slot,
                                kv_page_table_length,
                                new_token_count,
                            )
                        })
                })
            })
    }

    fn planned(
        scheduled: &'step ScheduledSequence,
        state_slot: &'step CudaStateSlot,
        kv_page_table_length: usize,
        new_token_count: u32,
    ) -> Result<Self, CudaBackendError> {
        Self::tokens(scheduled)
            .and_then(|tokens| {
                tokens
                    .last()
                    .map_or(Ok(()), |&SegmentToken { position, .. }| {
                        Self::ensure_position_within_kv_page_table(
                            scheduled.state_slot,
                            kv_page_table_length,
                            position,
                        )
                    })
                    .map(|()| tokens)
            })
            .and_then(|tokens| {
                Self::readout_requests(scheduled, new_token_count).and_then(|readout_requests| {
                    Self::segments(scheduled, new_token_count, tokens).map(
                        |SegmentedSequence {
                             initial_saves,
                             segments,
                         }| Self {
                            scheduled,
                            state_slot,
                            initial_saves,
                            segments,
                            readout_requests,
                        },
                    )
                })
            })
    }

    fn checked_assigned_kv_page_table_length(
        state_slot: u32,
        kv_pages: &[u32],
        CudaCacheCapacity {
            kv_pages: kv_page_count,
            ..
        }: CudaCacheCapacity,
        max_kv_pages_per_sequence: usize,
    ) -> Result<usize, CudaBackendError> {
        let kv_page_count = kv_page_count.get();

        if kv_pages.len() > max_kv_pages_per_sequence {
            return Err(
                CudaBackendError::KvPageTableLongerThanMaxKvPagesPerSequence {
                    state_slot,
                    kv_page_table_length: kv_pages.len(),
                    max_kv_pages_per_sequence,
                },
            );
        }

        kv_pages
            .iter()
            .find(|&&kv_page| kv_page >= kv_page_count)
            .map_or(Ok(kv_pages.len()), |&kv_page| {
                Err(CudaBackendError::KvPageOutsideCache {
                    state_slot,
                    kv_page,
                    kv_page_count,
                })
            })
    }

    fn ensure_position_within_kv_page_table(
        state_slot: u32,
        kv_page_table_length: usize,
        position: u32,
    ) -> Result<(), CudaBackendError> {
        usize::try_from(position / TOKENS_PER_KV_PAGE)
            .map_err(CudaBackendError::PageTableIndexExceedsUsize)
            .and_then(|page_table_index| {
                (page_table_index < kv_page_table_length)
                    .then_some(())
                    .ok_or(CudaBackendError::KvPageTableTooShort {
                        state_slot,
                        kv_page_table_length,
                        position,
                    })
            })
    }

    fn readout_requests(
        ScheduledSequence {
            state_slot,
            readout,
            ..
        }: &ScheduledSequence,
        new_token_count: u32,
    ) -> Result<Vec<ReadoutRequest>, CudaBackendError> {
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
                        .ok_or(CudaBackendError::NewTokenOffsetOutsideNewTokens {
                            state_slot: *state_slot,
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

    fn segments(
        ScheduledSequence {
            state_slot,
            first_new_token_position,
            recurrent_state_snapshot_saves,
            ..
        }: &'step ScheduledSequence,
        new_token_count: u32,
        tokens: Vec<SegmentToken>,
    ) -> Result<SegmentedSequence<'step>, CudaBackendError> {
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
                    .ok_or(CudaBackendError::SnapshotTokenCountOutsideStep {
                        state_slot: *state_slot,
                        snapshot_token_count: save.token_count,
                        first_new_token_position: *first_new_token_position,
                        new_token_count,
                    })
            })
            .collect::<Result<Vec<SnapshotSaveAtOffset<'step>>, CudaBackendError>>()
            .map(|offset_saves| {
                let saves_at = |new_token_offset: u32| -> Vec<&'step RecurrentStateSnapshotSave> {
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
                };
                let segment_ends: BTreeSet<u32> = offset_saves
                    .iter()
                    .map(
                        |&SnapshotSaveAtOffset {
                             new_token_offset, ..
                         }| new_token_offset,
                    )
                    .chain([new_token_count])
                    .filter(|&new_token_offset| new_token_offset > 0)
                    .collect();
                let mut remaining_tokens = tokens.into_iter().peekable();
                let mut segment_start = 0;
                let segments = segment_ends
                    .into_iter()
                    .map(|segment_end| {
                        let segment = SequenceSegment {
                            first_new_token_offset: segment_start,
                            token_count: segment_end.saturating_sub(segment_start),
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
                            saves: saves_at(segment_end),
                        };

                        segment_start = segment_end;

                        segment
                    })
                    .collect();

                SegmentedSequence {
                    initial_saves: saves_at(0),
                    segments,
                }
            })
    }

    fn tokens(
        ScheduledSequence {
            state_slot,
            first_new_token_position,
            new_token_ids,
            ..
        }: &ScheduledSequence,
    ) -> Result<Vec<SegmentToken>, CudaBackendError> {
        new_token_ids
            .iter()
            .zip(0_u32..)
            .map(|(&token_id, new_token_offset)| {
                first_new_token_position
                    .checked_add(new_token_offset)
                    .ok_or(CudaBackendError::TokenPositionExceedsU32 {
                        state_slot: *state_slot,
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
