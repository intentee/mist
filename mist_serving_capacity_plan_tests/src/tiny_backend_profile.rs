use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

#[must_use]
pub const fn tiny_backend_profile() -> BackendProfile {
    BackendProfile {
        tokens_per_kv_page: NonZeroU64::MIN.saturating_add(1),
        max_kv_pages_per_sequence: 3,
        step_token_budget: NonZeroU64::MIN.saturating_add(1),
        state_slot_count: 2,
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes: 0,
            graph_pool_bytes: 0,
            bytes_per_kv_page: NonZeroU64::MIN,
            bytes_per_state_slot: 1,
        },
    }
}
