#[cfg(feature = "cuda")]
use std::io;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_checkpoint_location::checkpoint_location_error::CheckpointLocationError;
#[cfg(feature = "cuda")]
use mist_cuda_catalogued_model_http_server::cuda_model_server_error::CudaModelServerError;
#[cfg(feature = "cuda")]
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
#[cfg(feature = "cuda")]
use mist_cuda_opened_device_with_kernels::cuda_serving_device_error::CudaServingDeviceError;
#[cfg(feature = "cuda")]
use mist_resolved_checkpoint_files::checkpoint_file_paths_error::CheckpointFilePathsError;

#[cfg(feature = "cuda")]
use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_supported_models::supported_models_error::SupportedModelsError;
#[cfg(feature = "cuda")]
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum MistCommandError {
    #[cfg(feature = "cuda")]
    #[error("the checkpoint files of {served_model_id} cannot be located")]
    CheckpointNotLocated {
        served_model_id: String,
        #[source]
        source: CheckpointLocationError,
    },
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
    #[error("the address the server listens at cannot be read")]
    ListeningAddressNotRead(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("that the server loads its model cannot be announced")]
    LoadingNotAnnounced(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the server cannot listen at its address")]
    ListenerNotBound(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the model is not quantized by `mist quantize`")]
    ModelNotQuantizable(#[source] Box<CudaCheckpointQuantizerError>),
    #[cfg(feature = "cuda")]
    #[error("the model cannot be quantized")]
    QuantizationFailed(#[source] Box<CudaCheckpointQuantizerError>),
    #[cfg(feature = "cuda")]
    #[error(
        "the source checkpoint and decision records are not in the Hugging Face cache; run `mist fetch` first"
    )]
    QuantizationSourcesNotCached(#[source] CheckpointLocationError),
    #[cfg(feature = "cuda")]
    #[error("the source checkpoint holds no single tokenizer to quantize with")]
    QuantizationTokenizerNotLocated(#[source] CheckpointFilePathsError),
    #[cfg(feature = "cuda")]
    #[error("the tokenizer of the source checkpoint cannot be opened")]
    QuantizationTokenizerNotOpened(#[source] TokenizerError),
    #[cfg(feature = "cuda")]
    #[error("interrupts of the quantization cannot be observed")]
    QuantizationInterruptHandlerNotInstalled(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("that the model is being quantized cannot be reported")]
    QuantizationNotAnnounced(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error(
        "the asynchronous runtime that observes interrupts of the quantization cannot be built"
    )]
    QuantizationRuntimeNotBuildable(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the asynchronous runtime cannot be built")]
    RuntimeNotBuildable(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the checkpoint holds no single tokenizer to serve with")]
    ServedTokenizerNotLocated(#[source] CheckpointFilePathsError),
    #[cfg(feature = "cuda")]
    #[error("the tokenizer of the served checkpoint cannot be opened")]
    ServedTokenizerNotOpened(#[source] TokenizerError),
    #[cfg(feature = "cuda")]
    #[error("the server cannot be started")]
    ServerNotStartable(#[source] CudaModelServerError),
    #[cfg(feature = "cuda")]
    #[error("the serving device cannot be opened")]
    ServingDeviceNotOpenable(#[source] CudaServingDeviceError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    ServingDeviceReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
    #[cfg(feature = "cuda")]
    #[error("serving or shutting down the server failed")]
    ServingOrShutdownFailed(#[source] CudaModelServerError),
}
