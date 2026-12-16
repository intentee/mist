use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;

#[must_use]
pub const fn tiny_capacity_plan() -> CapacityPlan {
    CapacityPlan {
        device_memory_budget_bytes: 6,
        host_pinned_memory_budget_bytes: 0,
        weights_and_workspace_bytes: 0,
        bytes_per_kv_page: 1,
        kv_page_count: 6,
        bytes_per_recurrent_state_slot: 0,
        recurrent_state_slot_count: 0,
        recurrent_state_snapshot_slot_count: 0,
        active_slots: 2,
        step_token_budget: 2,
        batch_row_capacity: 2,
        kv_pages_per_recurrent_state: 1,
        max_kv_pages_per_sequence: 3,
        served_context_tokens: 6,
        predicted_decode_millitokens_per_second_per_slot: 0,
        guaranteed_unshared_tokens_per_slot: 4,
        max_prompt_tokens: 4,
        embedding_placement: EmbeddingPlacement::Device,
        weight_compression: WeightCompression::None,
        mtp_draft_kv_window_tokens: 0,
        sla_warning: None,
    }
}
