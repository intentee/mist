use std::num::NonZeroU64;

use mist_backend::backend_profile::BackendProfile;

use crate::tiny_backend_profile::tiny_backend_profile;

#[must_use]
pub const fn tiny_byte_level_backend_profile() -> BackendProfile {
    BackendProfile {
        tokens_per_kv_page: NonZeroU64::MIN.saturating_add(15),
        max_kv_pages_per_sequence: 96,
        step_token_budget: NonZeroU64::MIN.saturating_add(255),
        ..tiny_backend_profile()
    }
}
