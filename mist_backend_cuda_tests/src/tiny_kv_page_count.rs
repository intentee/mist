use mist_backend::backend_profile::BackendProfile;

use crate::constants::TINY_KV_CELL_PAGE_COUNT;
use crate::constants::TINY_SEQUENCE_SLOT_COUNT;

#[must_use]
pub const fn tiny_kv_page_count(
    &BackendProfile {
        kv_pages_per_recurrent_state,
        ..
    }: &BackendProfile,
) -> u64 {
    (TINY_SEQUENCE_SLOT_COUNT as u64)
        .saturating_mul(kv_pages_per_recurrent_state)
        .saturating_add(TINY_KV_CELL_PAGE_COUNT as u64)
}
