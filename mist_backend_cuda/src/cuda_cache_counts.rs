use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::constants::TOKENS_PER_KV_PAGE;
use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaCacheCounts {
    pub state_slots: NonZeroU32,
    pub kv_pages: NonZeroU32,
    pub key_value_slots: NonZeroU32,
}

impl CudaCacheCounts {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a capacity plan without state slots or KV pages, or whose state slots, KV pages or KV slots do not fit 32 bits.
    pub fn of_capacity_plan(
        &CapacityPlan {
            kv_page_count,
            state_slot_count,
            ..
        }: &CapacityPlan,
    ) -> Result<Self, CudaBackendError> {
        NonZeroU64::new(state_slot_count)
            .ok_or(CudaBackendError::CapacityPlanWithoutStateSlots)
            .and_then(|state_slot_count| {
                NonZeroU32::try_from(state_slot_count)
                    .map_err(CudaBackendError::CapacityPlanStateSlotsExceedU32)
            })
            .and_then(|state_slots| {
                NonZeroU64::new(kv_page_count)
                    .ok_or(CudaBackendError::CapacityPlanWithoutKvPages)
                    .and_then(|kv_page_count| {
                        NonZeroU32::try_from(kv_page_count)
                            .map_err(CudaBackendError::CapacityPlanKvPagesExceedU32)
                    })
                    .and_then(|kv_pages| {
                        let kv_slots_exceed_u32 = CudaBackendError::CapacityPlanKvSlotsExceedU32 {
                            kv_page_count: kv_pages.get(),
                            tokens_per_kv_page: TOKENS_PER_KV_PAGE.get(),
                        };

                        kv_pages
                            .checked_mul(TOKENS_PER_KV_PAGE)
                            .ok_or(kv_slots_exceed_u32)
                            .map(|key_value_slots| Self {
                                state_slots,
                                kv_pages,
                                key_value_slots,
                            })
                    })
            })
    }
}
