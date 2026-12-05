use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_cuda_model_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;

#[derive(Debug, Error)]
pub enum ServedModelError {
    #[error("the serving device cannot be opened")]
    DeviceNotOpenable(#[source] CudaServingDeviceError),
    #[error("the address the server listens at cannot be read")]
    ListeningAddressNotRead(#[source] io::Error),
    #[error("the server cannot listen on a local port")]
    ListenerNotBound(#[source] io::Error),
    #[error("the server cannot be started")]
    ServerNotStartable(#[source] CudaModelServerError),
    #[error("the server ended with a failure, or its backend cannot be closed")]
    ServerEndedWithFailure(#[source] CudaModelServerError),
    #[error("the serving task cannot be joined")]
    ServingTaskNotJoined(#[source] JoinError),
}
