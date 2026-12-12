use std::error::Error;

use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::cuda_device_release_check_error::CudaDeviceReleaseCheckError;

/// # Errors
///
/// Returns the use's own failure when the only visible device is verified released after it, or the failure `release_not_verified` builds from [`CudaDeviceReleaseCheckError::UseSucceededAndReleaseNotVerified`] or [`CudaDeviceReleaseCheckError::UseFailedAndReleaseNotVerified`] when a handle still holds the device or its state cannot be read.
pub fn device_release_verified_after<TOutput, TUseError: Error + 'static>(
    use_device: impl FnOnce() -> Result<TOutput, TUseError>,
    release_not_verified: impl FnOnce(CudaDeviceReleaseCheckError<TUseError>) -> TUseError,
) -> Result<TOutput, TUseError> {
    let use_outcome = use_device();
    let release_check = CudaDevice::verify_only_visible_released();

    match use_outcome {
        Ok(output) => release_check
            .map(|()| output)
            .map_err(|release_check_failure| {
                release_not_verified(
                    CudaDeviceReleaseCheckError::UseSucceededAndReleaseNotVerified(
                        release_check_failure,
                    ),
                )
            }),
        Err(use_failure) => Err(match release_check {
            Ok(()) => use_failure,
            Err(release_check_failure) => release_not_verified(
                CudaDeviceReleaseCheckError::UseFailedAndReleaseNotVerified {
                    use_failure: Box::new(use_failure),
                    release_check_failure,
                },
            ),
        }),
    }
}
