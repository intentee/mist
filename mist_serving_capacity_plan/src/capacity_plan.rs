use std::num::NonZeroU64;

use serde::Serialize;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_model_variant::model_variant::ModelVariant;

use crate::capacity_budget::CapacityBudget;
use crate::capacity_plan_error::CapacityPlanError;
use crate::capacity_plan_json::CapacityPlanJson;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CapacityPlan {
    pub bytes_per_kv_page: u64,
    pub kv_page_count: u64,
    pub batch_row_capacity: u64,
    pub kv_pages_per_recurrent_state: u64,
    pub max_kv_pages_per_sequence: u64,
    pub served_context_tokens: u64,
}

impl CapacityPlan {
    /// # Errors
    ///
    /// Returns the [`CapacityPlanError`] that names the first reservation the memory budget cannot hold.
    pub fn new(
        variant: &dyn ModelVariant,
        memory_budget_bytes: u64,
        backend_profile: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        CapacityBudget::new(variant, memory_budget_bytes, backend_profile).and_then(
            |capacity_budget| {
                Self::planned(
                    &capacity_budget,
                    backend_profile,
                    variant.max_context_tokens(),
                )
            },
        )
    }

    fn planned(
        &CapacityBudget {
            served_model_id,
            memory_footprint:
                BackendMemoryFootprint {
                    bytes_per_kv_page, ..
                },
            remaining_bytes,
        }: &CapacityBudget,
        &BackendProfile {
            tokens_per_kv_page,
            max_kv_pages_per_sequence: declared_kv_pages_per_sequence,
            batch_row_capacity,
            kv_pages_per_recurrent_state,
            ..
        }: &BackendProfile,
        declared_context_tokens: u64,
    ) -> Result<Self, CapacityPlanError> {
        if batch_row_capacity == 0 {
            return Err(CapacityPlanError::BackendWithoutBatchRows { served_model_id });
        }

        let kv_page_count = remaining_bytes / bytes_per_kv_page;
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
            bytes_per_kv_page: bytes_per_kv_page.get(),
            kv_page_count,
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
                bytes_per_kv_page: 1,
                kv_page_count: 1,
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
