use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[derive(Debug, Error)]
pub enum CudaDeviceReleaseCheckError<TUseError> {
    #[error("the use of the device succeeded, but its release afterwards cannot be verified")]
    UseSucceededAndReleaseNotVerified(#[source] CudaDriverError),
    #[error(
        "the use of the device failed, and its release afterwards cannot be verified: {release_check_failure}"
    )]
    UseFailedAndReleaseNotVerified {
        #[source]
        use_failure: Box<TUseError>,
        release_check_failure: CudaDriverError,
    },
}
