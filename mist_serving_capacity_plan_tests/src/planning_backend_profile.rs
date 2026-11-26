use std::num::NonZeroU64;

use mist_backend::backend_profile::BackendProfile;

#[must_use]
pub const fn planning_backend_profile(state_slot_count: u64) -> BackendProfile {
    BackendProfile {
        tokens_per_kv_page: NonZeroU64::MIN.saturating_add(63),
        step_token_budget: NonZeroU64::MIN.saturating_add(63),
        workspace_bytes: 1_073_741_824,
        graph_pool_bytes: 536_870_912,
        state_slot_count,
    }
}
