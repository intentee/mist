use thiserror::Error;

#[derive(Debug, Error)]
pub enum CapacityPlanError {
    #[error("the backend of {served_model_id} states no state slot")]
    BackendWithoutStateSlots { served_model_id: &'static str },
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
        "{served_model_id} needs {max_kv_pages_per_sequence} KV pages for one sequence of its maximum context, but only {kv_page_count} KV pages remain"
    )]
    MaxContextSequenceDoesNotFit {
        served_model_id: &'static str,
        kv_page_count: u64,
        max_kv_pages_per_sequence: u64,
    },
    #[error(
        "{state_slot_count} state slots of {bytes_per_state_slot} B for {served_model_id} exceed the {remaining_bytes} B left after the fixed costs"
    )]
    StateSlotsExceedRemainingBudget {
        served_model_id: &'static str,
        state_slot_count: u64,
        bytes_per_state_slot: u64,
        remaining_bytes: u64,
    },
}
