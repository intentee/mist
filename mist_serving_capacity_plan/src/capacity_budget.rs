use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_model_memory_footprint::model_memory_footprint::ModelMemoryFootprint;
use mist_model_variant::model_variant::ModelVariant;

use crate::capacity_plan_error::CapacityPlanError;

pub struct CapacityBudget {
    pub served_model_id: &'static str,
    pub footprint: ModelMemoryFootprint,
    pub remaining_bytes: u64,
    pub max_kv_pages_per_sequence: u64,
}

impl CapacityBudget {
    pub fn new(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        &BackendProfile {
            tokens_per_kv_page,
            workspace_bytes,
            graph_pool_bytes,
            ..
        }: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        let served_model_id = variant.served_model_id();
        let memory_budget_bytes = device.memory_budget_bytes();

        ModelMemoryFootprint::new(variant.architecture(), tokens_per_kv_page)
            .map_err(CapacityPlanError::ModelMemoryFootprint)
            .and_then(|footprint| {
                let weight_bytes = footprint.weight_bytes;

                weight_bytes
                    .checked_add(workspace_bytes)
                    .and_then(|fixed_bytes| fixed_bytes.checked_add(graph_pool_bytes))
                    .and_then(|fixed_bytes| memory_budget_bytes.checked_sub(fixed_bytes))
                    .ok_or(CapacityPlanError::FixedCostsExceedBudget {
                        served_model_id,
                        memory_budget_bytes,
                        weight_bytes,
                        workspace_bytes,
                        graph_pool_bytes,
                    })
                    .map(|remaining_bytes| Self {
                        served_model_id,
                        footprint,
                        remaining_bytes,
                        max_kv_pages_per_sequence: variant
                            .max_context_tokens()
                            .div_ceil(tokens_per_kv_page.get()),
                    })
            })
    }

    pub fn most_state_slots_beside_full_context_sequence(
        &self,
        backend_state_slot_count: u64,
    ) -> u64 {
        let ModelMemoryFootprint {
            bytes_per_kv_page,
            bytes_per_state_slot,
            ..
        } = self.footprint;

        self.max_kv_pages_per_sequence
            .checked_mul(bytes_per_kv_page.get())
            .and_then(|full_context_sequence_bytes| {
                self.remaining_bytes
                    .checked_sub(full_context_sequence_bytes)
            })
            .map_or(0, |spare_bytes| {
                spare_bytes
                    .checked_div(bytes_per_state_slot)
                    .map_or(backend_state_slot_count, |fitting| {
                        fitting.min(backend_state_slot_count)
                    })
            })
    }
}
