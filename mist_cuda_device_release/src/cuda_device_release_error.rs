use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[derive(Debug, Error)]
pub enum CudaDeviceReleaseError<TUseError> {
    #[error("the device is not released after its use")]
    NotReleased(#[source] CudaDriverError),
    #[error("the use of the device failed")]
    UseFailed(#[source] TUseError),
    #[error(
        "the use of the device failed, and the device is not released after it: {release_failure}"
    )]
    UseFailedAndNotReleased {
        #[source]
        use_failure: TUseError,
        release_failure: CudaDriverError,
    },
}
