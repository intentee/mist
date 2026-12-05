use thiserror::Error;

use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;

#[derive(Debug, Error)]
pub enum UseOfTheDeviceFailure {
    #[error("the use of the device in the test failed")]
    Failed,
    #[error(transparent)]
    ReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
}
