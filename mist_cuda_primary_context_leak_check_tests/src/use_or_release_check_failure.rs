use thiserror::Error;

use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;

#[derive(Debug, Error)]
pub enum UseOrReleaseCheckFailure {
    #[error("the use of the device in the test failed")]
    UseFailed,
    #[error(transparent)]
    ReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
}
