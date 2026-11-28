use mist_backend::backend_profile::BackendProfile;

use crate::constants::TINY_SEQUENCE_SLOT_COUNT;
use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_recurrent_state_pages::tiny_recurrent_state_pages;

/// # Errors
///
/// Returns [`CudaBackendTestsError::RecurrentStatePageExceedsU32`] when a page past the pool does not fit 32 bits.
pub fn tiny_kv_pages_past_the_pool(
    profile: &BackendProfile,
) -> Result<Vec<u32>, CudaBackendTestsError> {
    tiny_recurrent_state_pages(profile, TINY_SEQUENCE_SLOT_COUNT)
}
