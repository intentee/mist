use std::num::NonZeroU64;

use serde::Serialize;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

use crate::capacity_budget::CapacityBudget;
use crate::capacity_plan_error::CapacityPlanError;
use crate::capacity_plan_json::CapacityPlanJson;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CapacityPlan {
    pub device_memory_budget_bytes: u64,
    pub host_pinned_memory_budget_bytes: u64,
    pub weights_and_workspace_bytes: u64,
    pub bytes_per_kv_page: u64,
    pub kv_page_count: u64,
    pub bytes_per_recurrent_state_slot: u64,
    pub recurrent_state_slot_count: u64,
    pub recurrent_state_snapshot_slot_count: u64,
    pub step_token_budget: u64,
    pub batch_row_capacity: u64,
    pub kv_pages_per_recurrent_state: u64,
    pub max_kv_pages_per_sequence: u64,
    pub served_context_tokens: u64,
}

impl CapacityPlan {
    /// Derives deterministic VRAM and host-RAM pool capacities for `backend_profile`.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityPlanError`] when `backend_profile` has zero batch row capacity or when the device or host memory budget cannot hold fixed costs, recurrent state slots, and a one-page request.
    pub fn new(
        served_model_id: &'static str,
        declared_context_tokens: u64,
        device_memory_budget_bytes: u64,
        host_pinned_memory_budget_bytes: u64,
        backend_profile: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        CapacityBudget::new(
            served_model_id,
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            backend_profile,
        )
        .and_then(|capacity_budget| {
            Self::planned(&capacity_budget, backend_profile, declared_context_tokens)
        })
    }

    fn planned(
        &CapacityBudget {
            served_model_id,
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            memory_footprint:
                BackendMemoryFootprint {
                    weights_and_workspace_bytes,
                    bytes_per_kv_page,
                    bytes_per_recurrent_state_slot,
                    recurrent_state_slot_count,
                    recurrent_state_snapshot_slot_count,
                    ..
                },
            remaining_kv_pool_bytes,
        }: &CapacityBudget,
        &BackendProfile {
            tokens_per_kv_page,
            max_kv_pages_per_sequence: declared_kv_pages_per_sequence,
            step_token_budget,
            batch_row_capacity,
            kv_pages_per_recurrent_state,
            ..
        }: &BackendProfile,
        declared_context_tokens: u64,
    ) -> Result<Self, CapacityPlanError> {
        if batch_row_capacity == 0 {
            return Err(CapacityPlanError::BackendWithoutBatchRows { served_model_id });
        }

        let kv_page_count = remaining_kv_pool_bytes / bytes_per_kv_page;
        let one_request_kv_pages = kv_page_count
            .checked_sub(kv_pages_per_recurrent_state)
            .filter(|&one_request_kv_pages| one_request_kv_pages > 0)
            .ok_or(
                CapacityPlanError::BudgetCannotHoldOnePageRequestWithRecurrentState {
                    served_model_id,
                    kv_page_count,
                    kv_pages_per_recurrent_state,
                },
            )?;
        let max_kv_pages_per_sequence = one_request_kv_pages.min(declared_kv_pages_per_sequence);

        Ok(Self {
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            weights_and_workspace_bytes,
            bytes_per_kv_page: bytes_per_kv_page.get(),
            kv_page_count,
            bytes_per_recurrent_state_slot,
            recurrent_state_slot_count,
            recurrent_state_snapshot_slot_count,
            step_token_budget: step_token_budget.get(),
            batch_row_capacity,
            kv_pages_per_recurrent_state,
            max_kv_pages_per_sequence,
            served_context_tokens: declared_context_tokens
                .min(max_kv_pages_per_sequence.saturating_mul(tokens_per_kv_page.get())),
        })
    }

    /// # Errors
    ///
    /// Returns [`CapacityPlanError::NotSerializableToJson`] when the plan cannot be serialized.
    pub fn json(&self) -> Result<CapacityPlanJson, CapacityPlanError> {
        serde_json::to_string(self)
            .map(CapacityPlanJson::new)
            .map_err(CapacityPlanError::NotSerializableToJson)
    }

    #[must_use]
    pub const fn state_snapshot_interval_in_kv_pages(&self) -> NonZeroU64 {
        NonZeroU64::MIN.saturating_add(self.kv_pages_per_recurrent_state.saturating_sub(1))
    }
}

#[cfg(test)]
mod tests {
    use super::CapacityPlan;

    #[test]
    fn state_snapshots_fall_on_every_kv_page_without_recurrent_state() {
        assert_eq!(
            CapacityPlan {
                device_memory_budget_bytes: 1,
                host_pinned_memory_budget_bytes: 0,
                weights_and_workspace_bytes: 0,
                bytes_per_kv_page: 1,
                kv_page_count: 1,
                bytes_per_recurrent_state_slot: 0,
                recurrent_state_slot_count: 0,
                recurrent_state_snapshot_slot_count: 0,
                step_token_budget: 1,
                batch_row_capacity: 1,
                kv_pages_per_recurrent_state: 0,
                max_kv_pages_per_sequence: 1,
                served_context_tokens: 1,
            }
            .state_snapshot_interval_in_kv_pages()
            .get(),
            1
        );
    }
}
