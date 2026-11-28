use mist_backend::backend_profile::BackendProfile;

use crate::constants::TINY_KV_CELL_PAGE_COUNT;
use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns [`CudaBackendTestsError::RecurrentStatePageExceedsU32`] when a page of the sequence slot does not fit 32 bits.
pub fn tiny_recurrent_state_pages(
    &BackendProfile {
        kv_pages_per_recurrent_state,
        ..
    }: &BackendProfile,
    sequence_slot: u32,
) -> Result<Vec<u32>, CudaBackendTestsError> {
    let first_page = u64::from(sequence_slot)
        .saturating_mul(kv_pages_per_recurrent_state)
        .saturating_add(u64::from(TINY_KV_CELL_PAGE_COUNT));

    (first_page..first_page.saturating_add(kv_pages_per_recurrent_state))
        .map(|page| {
            u32::try_from(page).map_err(CudaBackendTestsError::RecurrentStatePageExceedsU32)
        })
        .collect()
}
