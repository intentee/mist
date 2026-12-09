use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_cuda_catalogued_model_http_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_opened_device_with_kernels::cuda_serving_device_error::CudaServingDeviceError;
use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;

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
