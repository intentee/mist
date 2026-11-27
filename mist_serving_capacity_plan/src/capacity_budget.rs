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
            max_kv_pages_per_sequence,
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
                max_kv_pages_per_sequence,
            })
    }
}
