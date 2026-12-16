use thiserror::Error;

#[derive(Debug, Error)]
pub enum CapacityPlanError {
    #[error(
        "{served_model_id} cannot serve {requested_active_slots} active slots at >= {required_decode_millitokens_per_second_per_slot} millitokens/s/slot (predicted {predicted_decode_millitokens_per_second_per_slot} millitokens/s/slot; max feasible active slots: {max_feasible_active_slots})"
    )]
    ActiveSlotsBelowSpeedSla {
        served_model_id: &'static str,
        requested_active_slots: u32,
        predicted_decode_millitokens_per_second_per_slot: u64,
        required_decode_millitokens_per_second_per_slot: u64,
        max_feasible_active_slots: u32,
    },
    #[error(
        "{served_model_id} cannot serve {requested_active_slots} active slots within the memory SLA (guaranteed {guaranteed_unshared_tokens_per_slot} < {required_guaranteed_unshared_tokens_per_slot} unshared tokens/slot, context {served_context_tokens} < {required_served_context_tokens}, prompt {max_prompt_tokens} < {required_max_prompt_tokens}; max feasible active slots: {max_feasible_active_slots})"
    )]
    ActiveSlotsViolateMemorySla {
        served_model_id: &'static str,
        requested_active_slots: u32,
        guaranteed_unshared_tokens_per_slot: u64,
        required_guaranteed_unshared_tokens_per_slot: u64,
        served_context_tokens: u64,
        required_served_context_tokens: u64,
        max_prompt_tokens: u64,
        required_max_prompt_tokens: u64,
        max_feasible_active_slots: u32,
    },
    #[error("the backend of {served_model_id} states no batch row")]
    BackendWithoutBatchRows { served_model_id: &'static str },
    #[error(
        "the fixed costs of {served_model_id} (weights and workspace {weights_and_workspace_bytes} B, graph pool {graph_pool_bytes} B) exceed the device budget of {memory_budget_bytes} B"
    )]
    FixedCostsExceedBudget {
        served_model_id: &'static str,
        memory_budget_bytes: u64,
        weights_and_workspace_bytes: u64,
        graph_pool_bytes: u64,
    },
    #[error(
        "the host pinned memory of {served_model_id} ({host_pinned_memory_bytes} B) exceeds the host pinned budget of {host_pinned_memory_budget_bytes} B"
    )]
    HostPinnedMemoryExceedsBudget {
        served_model_id: &'static str,
        host_pinned_memory_budget_bytes: u64,
        host_pinned_memory_bytes: u64,
    },
    #[error(
        "the recurrent state pool of {served_model_id} ({recurrent_state_slot_count} slots * {bytes_per_recurrent_state_slot} B) exceeds the {remaining_device_bytes} B remaining after fixed costs"
    )]
    RecurrentStatePoolExceedsRemainingBudget {
        served_model_id: &'static str,
        remaining_device_bytes: u64,
        bytes_per_recurrent_state_slot: u64,
        recurrent_state_slot_count: u64,
    },
    #[error(
        "{served_model_id} needs one KV page and {kv_pages_per_recurrent_state} pages of recurrent state for a one-page request, but only {kv_page_count} KV pages remain after fixed costs and recurrent state pool"
    )]
    BudgetCannotHoldOnePageRequestWithRecurrentState {
        served_model_id: &'static str,
        kv_page_count: u64,
        kv_pages_per_recurrent_state: u64,
    },
    #[error("the capacity plan cannot be serialized to JSON")]
    NotSerializableToJson(#[source] serde_json::Error),
}
