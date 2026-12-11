use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

use crate::capacity_plan_error::CapacityPlanError;

pub struct CapacityBudget {
    pub served_model_id: &'static str,
    pub memory_footprint: BackendMemoryFootprint,
    pub remaining_bytes: u64,
}

impl CapacityBudget {
    pub fn new(
        served_model_id: &'static str,
        memory_budget_bytes: u64,
        &BackendProfile {
            memory_footprint, ..
        }: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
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
            })
    }
}
