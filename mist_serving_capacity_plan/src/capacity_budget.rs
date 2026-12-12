use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

use crate::capacity_plan_error::CapacityPlanError;

pub struct CapacityBudget {
    pub served_model_id: &'static str,
    pub device_memory_budget_bytes: u64,
    pub host_pinned_memory_budget_bytes: u64,
    pub memory_footprint: BackendMemoryFootprint,
    pub remaining_kv_pool_bytes: u64,
}

impl CapacityBudget {
    pub fn new(
        served_model_id: &'static str,
        device_memory_budget_bytes: u64,
        host_pinned_memory_budget_bytes: u64,
        &BackendProfile {
            memory_footprint, ..
        }: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        let BackendMemoryFootprint {
            weights_and_workspace_bytes,
            graph_pool_bytes,
            host_pinned_memory_bytes,
            bytes_per_recurrent_state_slot,
            bytes_per_recurrent_state_snapshot_slot,
            recurrent_state_slot_count,
            recurrent_state_snapshot_slot_count,
            ..
        } = memory_footprint;

        (host_pinned_memory_bytes <= host_pinned_memory_budget_bytes)
            .then_some(())
            .ok_or(CapacityPlanError::HostPinnedMemoryExceedsBudget {
                served_model_id,
                host_pinned_memory_budget_bytes,
                host_pinned_memory_bytes,
            })
            .and_then(|()| {
                weights_and_workspace_bytes
                    .checked_add(graph_pool_bytes)
                    .and_then(|fixed_costs| device_memory_budget_bytes.checked_sub(fixed_costs))
                    .ok_or(CapacityPlanError::FixedCostsExceedBudget {
                        served_model_id,
                        memory_budget_bytes: device_memory_budget_bytes,
                        weights_and_workspace_bytes,
                        graph_pool_bytes,
                    })
            })
            .and_then(|remaining_device_bytes| {
                let reported_slot_count =
                    recurrent_state_slot_count.saturating_add(recurrent_state_snapshot_slot_count);
                let active_pool_bytes =
                    bytes_per_recurrent_state_slot.checked_mul(recurrent_state_slot_count);
                let snapshot_pool_bytes = bytes_per_recurrent_state_snapshot_slot
                    .checked_mul(recurrent_state_snapshot_slot_count);

                active_pool_bytes
                    .zip(snapshot_pool_bytes)
                    .and_then(|(active, snapshot)| active.checked_add(snapshot))
                    .and_then(|recurrent_pool_bytes| {
                        remaining_device_bytes.checked_sub(recurrent_pool_bytes)
                    })
                    .ok_or(
                        CapacityPlanError::RecurrentStatePoolExceedsRemainingBudget {
                            served_model_id,
                            remaining_device_bytes,
                            bytes_per_recurrent_state_slot,
                            recurrent_state_slot_count: reported_slot_count,
                        },
                    )
                    .map(|remaining_kv_pool_bytes| Self {
                        served_model_id,
                        device_memory_budget_bytes,
                        host_pinned_memory_budget_bytes,
                        memory_footprint,
                        remaining_kv_pool_bytes,
                    })
            })
    }
}
