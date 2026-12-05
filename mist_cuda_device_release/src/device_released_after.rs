use std::error::Error;

use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::cuda_device_release_error::CudaDeviceReleaseError;

/// # Errors
///
/// Returns [`CudaDeviceReleaseError::UseFailed`] when the use of the only visible device failed, [`CudaDeviceReleaseError::NotReleased`] when a handle of it still holds its primary context afterwards, or [`CudaDeviceReleaseError::UseFailedAndNotReleased`] when both happened.
pub fn device_released_after<TOutput, TUseError: Error + 'static>(
    use_outcome: Result<TOutput, TUseError>,
) -> Result<TOutput, CudaDeviceReleaseError<TUseError>> {
    let release_outcome = CudaDevice::verify_only_visible_released();

    match use_outcome {
        Ok(output) => release_outcome
            .map(|()| output)
            .map_err(CudaDeviceReleaseError::NotReleased),
        Err(use_failure) => Err(match release_outcome {
            Ok(()) => CudaDeviceReleaseError::UseFailed(use_failure),
            Err(release_failure) => CudaDeviceReleaseError::UseFailedAndNotReleased {
                use_failure,
                release_failure,
            },
        }),
    }
}
