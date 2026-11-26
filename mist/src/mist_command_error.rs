#[cfg(feature = "cuda")]
use std::io;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_backend_cuda::cuda_backend::CudaBackend;
#[cfg(feature = "cuda")]
use mist_cuda_generation_server::cuda_generation_server_error::CudaGenerationServerError;
#[cfg(feature = "cuda")]
use mist_cuda_serving_device::cuda_serving_device_error::CudaServingDeviceError;
#[cfg(feature = "cuda")]
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;

use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
#[cfg(feature = "cuda")]
use mist_server::mist_server_error::MistServerError;
use mist_supported_models::supported_models_error::SupportedModelsError;

#[derive(Debug, Error)]
pub enum MistCommandError {
    #[cfg(feature = "cuda")]
    #[error("the checkpoint of the model is not in the Hugging Face cache; run `mist fetch` first")]
    CheckpointNotCached(#[source] HuggingFaceCacheLookupError),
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
    ServerNotStartable(#[source] CudaGenerationServerError),
    #[cfg(feature = "cuda")]
    #[error("the serving device cannot be opened")]
    ServingDeviceNotOpenable(#[source] CudaServingDeviceError),
    #[cfg(feature = "cuda")]
    #[error("the server failed while serving")]
    ServingFailed(#[source] MistServerError<CudaBackend>),
    #[cfg(feature = "cuda")]
    #[error("the checkpoint holds {file_count} tokenizer files, not exactly one")]
    TokenizerNotExactlyOneFile { file_count: usize },
}
