use std::error::Error;

use crate::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use crate::device_release_verified_after::device_release_verified_after;

/// # Errors
///
/// Returns the use's own failure when the only visible device is verified released after it, or the failure `release_not_verified` builds when it is not; a successful use is returned unchecked, since what it built still holds the device.
pub fn device_release_verified_after_failure<TOutput, TUseError: Error + 'static>(
    use_device: impl FnOnce() -> Result<TOutput, TUseError>,
    release_not_verified: impl FnOnce(CudaDeviceReleaseCheckError<TUseError>) -> TUseError,
) -> Result<TOutput, TUseError> {
    use_device().or_else(|use_failure| {
        device_release_verified_after(|| Err(use_failure), release_not_verified)
    })
}
