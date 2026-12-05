use thiserror::Error;

#[derive(Debug, Error)]
pub enum CapacityPlanError {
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
        "{served_model_id} needs one KV page and {kv_pages_per_recurrent_state} pages of recurrent state for a one-page request, but only {kv_page_count} KV pages remain after the fixed costs"
    )]
    BudgetCannotHoldOnePageRequestWithRecurrentState {
        served_model_id: &'static str,
        kv_page_count: u64,
        kv_pages_per_recurrent_state: u64,
    },
    #[error("the capacity plan cannot be serialized to JSON")]
    NotSerializableToJson(#[source] serde_json::Error),
}
