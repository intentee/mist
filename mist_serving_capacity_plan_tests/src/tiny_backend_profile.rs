use std::num::NonZeroU64;

use mist_backend::backend_profile::BackendProfile;

#[must_use]
pub const fn tiny_backend_profile() -> BackendProfile {
    BackendProfile {
        tokens_per_kv_page: NonZeroU64::MIN.saturating_add(1),
        step_token_budget: NonZeroU64::MIN.saturating_add(1),
        workspace_bytes: 0,
        graph_pool_bytes: 0,
        state_slot_count: 2,
    }
}
