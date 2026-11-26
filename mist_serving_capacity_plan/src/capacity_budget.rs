use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_model_variant::model_variant::ModelVariant;

use crate::capacity_plan_error::CapacityPlanError;

pub struct CapacityBudget {
    pub served_model_id: &'static str,
    pub memory_footprint: BackendMemoryFootprint,
    pub remaining_bytes: u64,
    pub max_kv_pages_per_sequence: u64,
}

impl CapacityBudget {
    pub fn new(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        &BackendProfile {
            tokens_per_kv_page,
            memory_footprint,
            ..
        }: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        let served_model_id = variant.served_model_id();
        let memory_budget_bytes = device.memory_budget_bytes();
        let BackendMemoryFootprint {
            weights_and_workspace_bytes,
            graph_pool_bytes,
            ..
        } = memory_footprint;

        weights_and_workspace_bytes
            .checked_add(graph_pool_bytes)
            .and_then(|fixed_costs| memory_budget_bytes.checked_sub(fixed_costs))
            .ok_or(CapacityPlanError::FixedCostsExceedBudget {
                served_model_id,
                memory_budget_bytes,
                weights_and_workspace_bytes,
                graph_pool_bytes,
            })
            .map(|remaining_bytes| Self {
                served_model_id,
                memory_footprint,
                remaining_bytes,
                max_kv_pages_per_sequence: variant
                    .max_context_tokens()
                    .div_ceil(tokens_per_kv_page.get()),
            })
    }

    pub fn most_state_slots_beside_full_context_sequence(
        &self,
        backend_state_slot_count: u64,
    ) -> u64 {
        let BackendMemoryFootprint {
            bytes_per_kv_page,
            bytes_per_state_slot,
            ..
        } = self.memory_footprint;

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
