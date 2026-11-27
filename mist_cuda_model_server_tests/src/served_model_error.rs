use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_model_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;
use mist_server::mist_server_error::MistServerError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum ServedModelError {
    #[error("the backend cannot be closed after serving")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the serving device cannot be opened")]
    DeviceNotOpenable(#[source] CudaServingDeviceError),
    #[error("the address the server listens at cannot be reported")]
    ListeningAddressNotReported(#[source] io::Error),
    #[error("the server cannot listen on a local port")]
    ListenerNotBound(#[source] io::Error),
    #[error("the server cannot be started")]
    ServerNotStartable(#[source] CudaModelServerError),
    #[error("the server stopped before it was asked to shut down")]
    ServerStoppedBeforeShutdown,
    #[error("the server failed while serving")]
    ServingFailed(#[source] MistServerError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the serving task cannot be joined")]
    ServingTaskNotJoined(#[source] JoinError),
}
