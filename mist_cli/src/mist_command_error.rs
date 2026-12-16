#[cfg(feature = "cuda")]
use std::io;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
#[cfg(feature = "cuda")]
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
#[cfg(feature = "cuda")]
use mist_checkpoint_location::checkpoint_location_error::CheckpointLocationError;
#[cfg(feature = "cuda")]
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
#[cfg(feature = "cuda")]
use mist_cuda_generation_http_server::cuda_generation_server_error::CudaGenerationServerError;
#[cfg(feature = "cuda")]
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
#[cfg(feature = "cuda")]
use mist_cuda_opened_device_with_kernels::cuda_serving_device_error::CudaServingDeviceError;
#[cfg(feature = "cuda")]
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
#[cfg(feature = "cuda")]
use mist_resolved_checkpoint_files::checkpoint_file_paths_error::CheckpointFilePathsError;
#[cfg(feature = "cuda")]
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
#[cfg(feature = "cuda")]
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
#[cfg(feature = "cuda")]
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum MistCommandError {
    #[cfg(feature = "cuda")]
    #[error("the Qwen4 CUDA backend failed")]
    Backend(#[source] Box<Qwen4CudaBackendError>),
    #[cfg(feature = "cuda")]
    #[error("the requested serving configuration cannot satisfy the hardware and SLA contract")]
    CapacityPlan(#[source] CapacityPlanError),
    #[cfg(feature = "cuda")]
    #[error("the resolved checkpoint files are incomplete")]
    CheckpointFiles(#[source] CheckpointFilePathsError),
    #[cfg(feature = "cuda")]
    #[error("the checkpoint location cannot be read")]
    CheckpointLocation(#[source] CheckpointLocationError),
    #[cfg(feature = "cuda")]
    #[error("the CUDA driver failed")]
    CudaDriver(#[source] CudaDriverError),
    #[cfg(feature = "cuda")]
    #[error("the CUDA kernels cannot be unloaded")]
    CudaKernels(#[source] KernelFamiliesError),
    #[cfg(feature = "cuda")]
    #[error("the CUDA serving device cannot be opened")]
    CudaServingDevice(#[source] Box<CudaServingDeviceError>),
    #[error("the model cannot be downloaded")]
    Download(#[source] HuggingFaceDownloadError),
    #[cfg(feature = "cuda")]
    #[error("HTTP listener or signal I/O failed")]
    Io(#[source] io::Error),
    #[cfg(feature = "cuda")]
    #[error("the generation HTTP server stopped with an error")]
    Server(#[source] Box<MistServerError<Qwen4CudaBackend, LlguidanceTokenConstraintError>>),
    #[cfg(feature = "cuda")]
    #[error("the generation HTTP server cannot start")]
    ServerStart(#[source] Box<CudaGenerationServerError>),
    #[cfg(feature = "cuda")]
    #[error("the checkpoint tokenizer cannot be opened")]
    Tokenizer(#[source] TokenizerError),
    #[error("unsupported model `{served_model_id}`; expected `{expected_model_id}`")]
    UnsupportedModel {
        served_model_id: String,
        expected_model_id: &'static str,
    },
}
