use std::num::NonZeroU64;

use serde::Serialize;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

use crate::capacity_budget::CapacityBudget;
use crate::capacity_plan_error::CapacityPlanError;
use crate::capacity_plan_json::CapacityPlanJson;
use crate::embedding_placement::EmbeddingPlacement;
use crate::sla_compliance_warning::SlaComplianceWarning;
use crate::startup_execution_plan::StartupExecutionPlan;
use crate::weight_compression::WeightCompression;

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
    pub active_slots: u32,
    pub step_token_budget: u64,
    pub batch_row_capacity: u64,
    pub kv_pages_per_recurrent_state: u64,
    pub max_kv_pages_per_sequence: u64,
    pub served_context_tokens: u64,
    pub predicted_decode_millitokens_per_second_per_slot: u64,
    pub guaranteed_unshared_tokens_per_slot: u64,
    pub max_prompt_tokens: u64,
    pub embedding_placement: EmbeddingPlacement,
    pub weight_compression: WeightCompression,
    pub mtp_draft_kv_window_tokens: u64,
    pub sla_warning: Option<SlaComplianceWarning>,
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

    /// Applies the startup planner's placement, SLA prediction, and bounded context metadata.
    #[must_use]
    pub fn with_startup_execution_plan(
        mut self,
        StartupExecutionPlan {
            active_slots,
            embedding_placement,
            weight_compression,
            served_context_tokens,
            max_prompt_tokens,
            predicted_decode_millitokens_per_second_per_slot,
            mtp_draft_kv_window_tokens,
            sla_warning,
            ..
        }: StartupExecutionPlan,
    ) -> Self {
        self.active_slots = active_slots.get();
        self.embedding_placement = embedding_placement;
        self.weight_compression = weight_compression;
        self.served_context_tokens = self.served_context_tokens.min(served_context_tokens);
        self.max_prompt_tokens = max_prompt_tokens.min(self.served_context_tokens);
        self.predicted_decode_millitokens_per_second_per_slot =
            predicted_decode_millitokens_per_second_per_slot;
        self.mtp_draft_kv_window_tokens = mtp_draft_kv_window_tokens;
        self.sla_warning = sla_warning;
        self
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
        let served_context_tokens = declared_context_tokens
            .min(max_kv_pages_per_sequence.saturating_mul(tokens_per_kv_page.get()));
        let net_kv_pages = kv_page_count
            .saturating_sub(batch_row_capacity.saturating_mul(kv_pages_per_recurrent_state));
        let guaranteed_unshared_tokens_per_slot = NonZeroU64::new(batch_row_capacity)
            .map_or(0, |rows| net_kv_pages / rows)
            .saturating_mul(tokens_per_kv_page.get());
        let max_prompt_tokens = served_context_tokens.saturating_sub(tokens_per_kv_page.get());

        Ok(Self {
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            weights_and_workspace_bytes,
            bytes_per_kv_page: bytes_per_kv_page.get(),
            kv_page_count,
            bytes_per_recurrent_state_slot,
            recurrent_state_slot_count,
            recurrent_state_snapshot_slot_count,
            active_slots: u32::try_from(batch_row_capacity).unwrap_or(u32::MAX),
            step_token_budget: step_token_budget.get(),
            batch_row_capacity,
            kv_pages_per_recurrent_state,
            max_kv_pages_per_sequence,
            served_context_tokens,
            predicted_decode_millitokens_per_second_per_slot: 0,
            guaranteed_unshared_tokens_per_slot,
            max_prompt_tokens,
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::None,
            mtp_draft_kv_window_tokens: 0,
            sla_warning: None,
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

    /// Returns the power-of-two KV-page stride between periodic recurrent-state prefix snapshots.
    #[must_use]
    pub const fn state_snapshot_interval_in_kv_pages(&self) -> NonZeroU64 {
        let pages = match self
            .kv_pages_per_recurrent_state
            .checked_next_power_of_two()
        {
            Some(power_of_two) => power_of_two,
            None => u64::MAX,
        };
        NonZeroU64::MIN.saturating_add(pages.saturating_sub(1))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;

    use crate::capacity_plan::CapacityPlan;
    use crate::embedding_placement::EmbeddingPlacement;
    use crate::sla_compliance_warning::SlaComplianceWarning;
    use crate::startup_execution_plan::StartupExecutionPlan;
    use crate::weight_compression::WeightCompression;

    #[test]
    fn state_snapshots_align_to_power_of_two_kv_pages() {
        let mut plan = CapacityPlan {
            device_memory_budget_bytes: 1,
            host_pinned_memory_budget_bytes: 0,
            weights_and_workspace_bytes: 0,
            bytes_per_kv_page: 1,
            kv_page_count: 1,
            bytes_per_recurrent_state_slot: 0,
            recurrent_state_slot_count: 0,
            recurrent_state_snapshot_slot_count: 0,
            active_slots: 1,
            step_token_budget: 1,
            batch_row_capacity: 1,
            kv_pages_per_recurrent_state: 0,
            max_kv_pages_per_sequence: 1,
            served_context_tokens: 1,
            predicted_decode_millitokens_per_second_per_slot: 0,
            guaranteed_unshared_tokens_per_slot: 1,
            max_prompt_tokens: 0,
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::None,
            mtp_draft_kv_window_tokens: 0,
            sla_warning: None,
        };
        assert_eq!(plan.state_snapshot_interval_in_kv_pages().get(), 1);
        plan.kv_pages_per_recurrent_state = 26;
        assert_eq!(plan.state_snapshot_interval_in_kv_pages().get(), 32);
        plan.kv_pages_per_recurrent_state = u64::MAX;
        assert_eq!(plan.state_snapshot_interval_in_kv_pages(), NonZeroU64::MAX);

        let warning = SlaComplianceWarning {
            served_model_id: "qwen4-35b-a3b",
            active_slots: 64,
            max_sla_compliant_active_slots: 32,
            predicted_decode_millitokens_per_second_per_slot: 74_916,
            required_decode_millitokens_per_second_per_slot: 100_000,
            guaranteed_unshared_tokens_per_slot: 2_176,
            required_guaranteed_unshared_tokens_per_slot: 8_192,
            served_context_tokens: 65_536,
            required_served_context_tokens: 32_768,
            max_prompt_tokens: 65_472,
            required_max_prompt_tokens: 16_384,
        };
        let warning_text = warning.to_string();
        assert!(warning_text.contains("64 active slots"));
        assert!(warning_text.contains("max SLA-compliant active slots: 32"));

        let updated = plan.with_startup_execution_plan(StartupExecutionPlan {
            active_slots: NonZeroU32::MIN.saturating_add(31),
            embedding_placement: EmbeddingPlacement::MappedPinnedHost,
            weight_compression: WeightCompression::Dfloat11StaticBf16,
            kv_page_count: NonZeroU32::MIN.saturating_add(6_150),
            served_context_tokens: 65_536,
            max_prompt_tokens: 65_472,
            guaranteed_unshared_tokens_per_slot: 12_288,
            predicted_decode_millitokens_per_second_per_slot: 118_000,
            mtp_draft_kv_window_tokens: 2_048,
            required_host_pinned_bytes: 5_577_000_000,
            device_weights_bytes: 22_130_000_000,
            max_kv_pages_per_sequence: NonZeroU64::MIN.saturating_add(1_023),
            sla_warning: Some(warning),
        });
        assert_eq!(
            updated.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(
            updated.weight_compression,
            WeightCompression::Dfloat11StaticBf16
        );
        assert_eq!(updated.mtp_draft_kv_window_tokens, 2_048);
        assert_eq!(updated.sla_warning, Some(warning));
    }
}
