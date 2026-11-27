#[cfg(feature = "cuda")]
use std::io;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_backend_cuda::cuda_backend::CudaBackend;
#[cfg(feature = "cuda")]
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
#[cfg(feature = "cuda")]
use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
#[cfg(feature = "cuda")]
use mist_cuda_model_server::cuda_model_server_error::CudaModelServerError;
#[cfg(feature = "cuda")]
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;
#[cfg(feature = "cuda")]
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
#[cfg(feature = "cuda")]
use mist_server::mist_server_error::MistServerError;
use mist_supported_models::supported_models_error::SupportedModelsError;

#[derive(Debug, Error)]
pub enum MistCommandError {
    #[cfg(feature = "cuda")]
    #[error("the backend cannot be closed after serving")]
    BackendNotClosed(#[source] CudaBackendError),
    #[cfg(feature = "cuda")]
    #[error("the checkpoint files of the model cannot be located")]
    CheckpointNotLocated(#[source] CheckpointFilePathsError),
    #[error("the model cannot be downloaded")]
    Download {
        #[source]
        source: HuggingFaceDownloadError,
    },
    #[error("the model is not supported")]
    ModelLookup {
        #[source]
        source: SupportedModelsError,
    },
    #[cfg(feature = "cuda")]
    #[error("interrupts of the server cannot be observed")]
    InterruptHandlerNotInstalled(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the address the server listens at cannot be reported")]
    ListeningAddressNotReported(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the server cannot listen at its address")]
    ListenerNotBound(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the asynchronous runtime cannot be built")]
    RuntimeNotBuildable(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the server cannot be started")]
    ServerNotStartable(#[source] CudaModelServerError),
    #[cfg(feature = "cuda")]
    #[error("the serving device cannot be opened")]
    ServingDeviceNotOpenable(#[source] CudaServingDeviceError),
    #[cfg(feature = "cuda")]
    #[error("the server failed while serving")]
    ServingFailed(#[source] MistServerError<CudaBackend, LlguidanceTokenConstraintError>),
}
