use std::collections::BTreeMap;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_cache_counts::CudaCacheCounts;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaStateSlotRegions {
    pub fragments_by_state_slot: BTreeMap<u32, Vec<CudaDeviceRegion>>,
    pub bytes_per_state_slot: usize,
}

impl CudaStateSlotRegions {
    pub fn of_memory_layout(
        memory: &CudaMemoryLayout,
        &CudaCacheCounts { state_slots, .. }: &CudaCacheCounts,
    ) -> Result<Self, CudaBackendError> {
        let state_slot_count = state_slots.get();

        usize::try_from(memory.bytes_per_state_slot)
            .map_err(CudaBackendError::BytesPerStateSlotExceedsUsize)
            .and_then(|bytes_per_state_slot| {
                (0..state_slot_count)
                    .try_fold(
                        BTreeMap::new(),
                        |mut fragments_by_state_slot, state_slot| {
                            memory
                                .checked_state_slot_fragments(state_slot)
                                .ok_or(CudaBackendError::StateSlotOutsideBackend {
                                    state_slot,
                                    state_slot_count,
                                })
                                .map(|fragments| {
                                    fragments_by_state_slot.insert(state_slot, fragments);

                                    fragments_by_state_slot
                                })
                        },
                    )
                    .map(|fragments_by_state_slot| Self {
                        fragments_by_state_slot,
                        bytes_per_state_slot,
                    })
            })
    }
}
