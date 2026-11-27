use std::collections::BTreeSet;
use std::iter;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;

use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_state_slot_regions::CudaStateSlotRegions;
use crate::offset_save::OffsetSave;
use crate::readout_kind::ReadoutKind;
use crate::readout_request::ReadoutRequest;
use crate::segment_token::SegmentToken;
use crate::segmented_sequence::SegmentedSequence;
use crate::sequence_segment::SequenceSegment;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedSequence<'step> {
    pub scheduled: &'step ScheduledSequence,
    pub state_slot_fragments: &'step [CudaDeviceRegion],
    pub kv_page_table_length: u32,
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
        CudaStateSlotRegions {
            fragments_by_state_slot,
            ..
        }: &'step CudaStateSlotRegions,
    ) -> Result<Self, CudaBackendError> {
        let state_slot = scheduled.state_slot;
        let state_slot_count = cache_capacity.state_slots.get();

        fragments_by_state_slot
            .get(&state_slot)
            .ok_or(CudaBackendError::StateSlotOutsideBackend {
                state_slot,
                state_slot_count,
            })
            .and_then(|state_slot_fragments| {
                Self::checked_kv_page_table(scheduled, cache_capacity).and_then(
                    |kv_page_table_length| {
                        u32::try_from(scheduled.new_token_ids.len())
                            .map_err(CudaBackendError::NewTokenCountExceedsU32)
                            .and_then(|new_token_count| {
                                Self::planned(
                                    scheduled,
                                    state_slot_fragments,
                                    kv_page_table_length,
                                    new_token_count,
                                )
                            })
                    },
                )
            })
    }

    fn planned(
        scheduled: &'step ScheduledSequence,
        state_slot_fragments: &'step [CudaDeviceRegion],
        kv_page_table_length: u32,
        new_token_count: u32,
    ) -> Result<Self, CudaBackendError> {
        Self::tokens(scheduled).and_then(|tokens| {
            Self::readout_requests(scheduled, new_token_count).and_then(|readout_requests| {
                Self::segments(scheduled, new_token_count, tokens).map(
                    |SegmentedSequence {
                         initial_saves,
                         segments,
                     }| Self {
                        scheduled,
                        state_slot_fragments,
                        kv_page_table_length,
                        initial_saves,
                        segments,
                        readout_requests,
                    },
                )
            })
        })
    }

    fn checked_kv_page_table(
        ScheduledSequence {
            state_slot,
            kv_page_table,
            ..
        }: &ScheduledSequence,
        CudaCacheCapacity { kv_pages, .. }: CudaCacheCapacity,
    ) -> Result<u32, CudaBackendError> {
        let kv_page_count = kv_pages.get();

        kv_page_table
            .iter()
            .find(|&&kv_page| kv_page >= kv_page_count)
            .map_or(Ok(()), |&kv_page| {
                Err(CudaBackendError::KvPageOutsideCache {
                    state_slot: *state_slot,
                    kv_page,
                    kv_page_count,
                })
            })
            .and_then(|()| {
                u32::try_from(kv_page_table.len())
                    .map_err(CudaBackendError::KvPageTableLengthExceedsU32)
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
                    .map(|new_token_offset| OffsetSave {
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
            .collect::<Result<Vec<OffsetSave<'step>>, CudaBackendError>>()
            .map(|offset_saves| {
                let saves_at = |new_token_offset: u32| -> Vec<&'step RecurrentStateSnapshotSave> {
                    offset_saves
                        .iter()
                        .filter(
                            |&&OffsetSave {
                                 new_token_offset: save_offset,
                                 ..
                             }| save_offset == new_token_offset,
                        )
                        .map(|&OffsetSave { save, .. }| save)
                        .collect()
                };
                let segment_ends: BTreeSet<u32> = offset_saves
                    .iter()
                    .map(
                        |&OffsetSave {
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
            kv_page_table,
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
                    .and_then(|position| {
                        usize::try_from(position / TOKENS_PER_KV_PAGE)
                            .map_err(CudaBackendError::PageTableIndexExceedsUsize)
                            .and_then(|page_table_index| {
                                kv_page_table.get(page_table_index).ok_or(
                                    CudaBackendError::KvPageTableTooShort {
                                        state_slot: *state_slot,
                                        kv_page_table_length: kv_page_table.len(),
                                        position,
                                    },
                                )
                            })
                            .and_then(|&kv_page| {
                                kv_page
                                    .checked_mul(TOKENS_PER_KV_PAGE.get())
                                    .and_then(|page_start| {
                                        page_start.checked_add(position % TOKENS_PER_KV_PAGE)
                                    })
                                    .ok_or(CudaBackendError::KeyValueSlotExceedsU32 { kv_page })
                            })
                            .map(|key_value_slot| SegmentToken {
                                new_token_offset,
                                token_id,
                                position,
                                key_value_slot,
                            })
                    })
            })
            .collect()
    }
}
