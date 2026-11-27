use std::collections::BTreeMap;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_state_slot::CudaStateSlot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaStateSlotRegions {
    pub state_slots: BTreeMap<u32, CudaStateSlot>,
    pub bytes_per_state_slot: usize,
}

impl CudaStateSlotRegions {
    pub fn of_memory_layout(
        memory: &CudaMemoryLayout,
        CudaCacheCapacity { state_slots, .. }: CudaCacheCapacity,
        &CudaStepCapacity {
            max_kv_pages_per_sequence,
            ..
        }: &CudaStepCapacity,
    ) -> Result<Self, CudaBackendError> {
        let state_slot_count = state_slots.get();
        let kv_page_table_region_byte_count =
            checked_region_byte_count(&[max_kv_pages_per_sequence.get()], size_of::<u32>());

        usize::try_from(memory.bytes_per_state_slot)
            .map_err(CudaBackendError::BytesPerStateSlotExceedsUsize)
            .and_then(|bytes_per_state_slot| {
                (0..state_slot_count)
                    .try_fold(BTreeMap::new(), |mut state_slots, state_slot| {
                        memory
                            .checked_state_slot_fragments(state_slot)
                            .ok_or(CudaBackendError::StateSlotOutsideBackend {
                                state_slot,
                                state_slot_count,
                            })
                            .and_then(|recurrent_state_fragments| {
                                state_slot
                                    .checked_mul(max_kv_pages_per_sequence.get())
                                    .ok_or(CudaBackendError::KvPageTableOffsetExceedsU32 {
                                        state_slot,
                                    })
                                    .and_then(|kv_page_table_offset| {
                                        checked_region_byte_count(
                                            &[kv_page_table_offset],
                                            size_of::<u32>(),
                                        )
                                        .and_then(|byte_offset| {
                                            kv_page_table_region_byte_count.map(|byte_count| {
                                                memory
                                                    .workspace
                                                    .kv_page_tables
                                                    .sub_region(byte_offset, byte_count)
                                            })
                                        })
                                        .ok_or(
                                            CudaBackendError::KvPageTableRegionByteCountOverflow {
                                                state_slot,
                                            },
                                        )
                                        .and_then(|kv_page_table_region| {
                                            kv_page_table_region.map_err(
                                                CudaBackendError::KvPageTableRegionNotCarved,
                                            )
                                        })
                                        .map(
                                            |kv_page_table_region| {
                                                state_slots.insert(
                                                    state_slot,
                                                    CudaStateSlot {
                                                        recurrent_state_fragments,
                                                        kv_page_table_region,
                                                        kv_page_table_offset,
                                                    },
                                                );

                                                state_slots
                                            },
                                        )
                                    })
                            })
                    })
                    .map(|state_slots| Self {
                        state_slots,
                        bytes_per_state_slot,
                    })
            })
    }
}
