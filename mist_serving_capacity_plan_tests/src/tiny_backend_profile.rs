use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

#[must_use]
pub const fn tiny_backend_profile() -> BackendProfile {
    BackendProfile {
        tokens_per_kv_page: NonZeroU64::MIN.saturating_add(1),
        max_kv_pages_per_sequence: 3,
        step_token_budget: NonZeroU64::MIN.saturating_add(1),
        batch_row_capacity: 2,
        kv_pages_per_recurrent_state: 1,
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes: 0,
            graph_pool_bytes: 0,
            host_pinned_memory_bytes: 0,
            bytes_per_kv_page: NonZeroU64::MIN,
            bytes_per_recurrent_state_slot: 0,
            bytes_per_recurrent_state_snapshot_slot: 0,
            recurrent_state_slot_count: 0,
            recurrent_state_snapshot_slot_count: 0,
        },
    }
}
