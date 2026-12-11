use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::constants::TINY_MAX_CONTEXT_TOKENS;
use crate::constants::TINY_SEQUENCE_SLOT_COUNT;
use crate::tiny_kv_page_count::tiny_kv_page_count;

#[must_use]
pub fn tiny_capacity_plan(profile: &BackendProfile) -> CapacityPlan {
    let &BackendProfile {
        tokens_per_kv_page,
        step_token_budget,
        kv_pages_per_recurrent_state,
        memory_footprint:
            BackendMemoryFootprint {
                weights_and_workspace_bytes,
                host_pinned_memory_bytes,
                bytes_per_kv_page,
                bytes_per_recurrent_state_slot,
                recurrent_state_slot_count,
                ..
            },
        ..
    } = profile;

    CapacityPlan {
        device_memory_budget_bytes: weights_and_workspace_bytes,
        host_pinned_memory_budget_bytes: host_pinned_memory_bytes,
        weights_and_workspace_bytes,
        bytes_per_kv_page: bytes_per_kv_page.get(),
        kv_page_count: tiny_kv_page_count(profile),
        bytes_per_recurrent_state_slot,
        recurrent_state_slot_count,
        step_token_budget: step_token_budget.get(),
        batch_row_capacity: u64::from(TINY_SEQUENCE_SLOT_COUNT),
        kv_pages_per_recurrent_state,
        max_kv_pages_per_sequence: TINY_MAX_CONTEXT_TOKENS.div_ceil(tokens_per_kv_page.get()),
        served_context_tokens: TINY_MAX_CONTEXT_TOKENS,
    }
}
