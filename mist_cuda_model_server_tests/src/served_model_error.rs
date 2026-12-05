use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_cuda_device_release_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_cuda_model_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;

#[derive(Debug, Error)]
pub enum ServedModelError {
    #[error("the serving device cannot be opened")]
    DeviceNotOpenable(#[source] CudaServingDeviceError),
    #[error(transparent)]
    DeviceReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
    #[error("the address the server listens at cannot be read")]
    ListeningAddressNotRead(#[source] io::Error),
    #[error("the server cannot listen on a local port")]
    ListenerNotBound(#[source] io::Error),
    #[error("the server did not shut down cleanly")]
    ServerNotShutDownCleanly(#[source] CudaModelServerError),
    #[error("the server cannot be started")]
    ServerNotStartable(#[source] CudaModelServerError),
    #[error("the serving task cannot be joined")]
    ServingTaskNotJoined(#[source] JoinError),
}
