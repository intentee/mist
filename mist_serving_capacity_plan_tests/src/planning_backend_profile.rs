use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;

#[must_use]
pub const fn planning_backend_profile() -> BackendProfile {
    let tokens_per_kv_page = NonZeroU64::MIN.saturating_add(63);
    let bytes_per_kv_page = NonZeroU64::MIN.saturating_add(786_431);

    BackendProfile {
        tokens_per_kv_page,
        max_kv_pages_per_sequence: 4_096,
        step_token_budget: NonZeroU64::MIN.saturating_add(63),
        batch_row_capacity: 256,
        kv_pages_per_recurrent_state: 26,
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes: 2_578_533_056,
            graph_pool_bytes: 536_870_912,
            host_pinned_memory_bytes: 0,
            bytes_per_kv_page,
            bytes_per_recurrent_state_slot: 0,
            bytes_per_recurrent_state_snapshot_slot: 0,
            recurrent_state_slot_count: 0,
            recurrent_state_snapshot_slot_count: 0,
        },
    }
}
