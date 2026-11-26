use thiserror::Error;

use mist_model_memory_footprint::model_memory_footprint_error::ModelMemoryFootprintError;

#[derive(Debug, Error)]
pub enum CapacityPlanError {
    #[error(
        "the fixed costs of {served_model_id} (weights {weight_bytes} B, workspace {workspace_bytes} B, graph pool {graph_pool_bytes} B) exceed the device budget of {memory_budget_bytes} B"
    )]
    FixedCostsExceedBudget {
        served_model_id: &'static str,
        memory_budget_bytes: u64,
        weight_bytes: u64,
        workspace_bytes: u64,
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
        "{served_model_id} leaves no room for one state slot beside one sequence of its maximum context"
    )]
    NoStateSlotBesideFullContextSequence { served_model_id: &'static str },
    #[error("the memory footprint of the model cannot be computed")]
    ModelMemoryFootprint(#[source] ModelMemoryFootprintError),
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
