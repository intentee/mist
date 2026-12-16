use std::io;
use std::time::Duration;

use thiserror::Error;
#[cfg(feature = "cuda")]
use tokio::task::JoinError;

#[cfg(feature = "cuda")]
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
#[cfg(feature = "cuda")]
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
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
use mist_resolved_checkpoint_files::checkpoint_file_paths_error::CheckpointFilePathsError;
#[cfg(feature = "cuda")]
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
#[cfg(feature = "cuda")]
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::failed_trial::FailedTrial;

#[derive(Debug, Error)]
pub enum ModelTrialsError {
    #[cfg(feature = "cuda")]
    #[error("the Qwen4 backend capacity cannot be derived for {served_model_id}")]
    BackendCapacityNotDerived {
        served_model_id: &'static str,
        #[source]
        source: Box<Qwen4CudaBackendError>,
    },
    #[cfg(feature = "cuda")]
    #[error("the Qwen4 backend of {served_model_id} cannot be unloaded")]
    BackendNotUnloaded {
        served_model_id: &'static str,
        #[source]
        source: Box<Qwen4CudaBackendError>,
    },
    #[cfg(feature = "cuda")]
    #[error("the startup execution plan for {served_model_id} was rejected")]
    CapacityPlanRejected {
        served_model_id: &'static str,
        #[source]
        source: CapacityPlanError,
    },
    #[error("the checkpoint of {served_model_id} cannot be provisioned")]
    CheckpointNotProvisioned {
        served_model_id: &'static str,
        #[source]
        source: HuggingFaceDownloadError,
    },
    #[cfg(feature = "cuda")]
    #[error("the CUDA device cannot be closed or verified released")]
    CudaDeviceNotReleased {
        #[source]
        source: CudaDriverError,
    },
    #[cfg(feature = "cuda")]
    #[error("the CUDA kernels cannot be unloaded")]
    CudaKernelsNotUnloaded {
        #[source]
        source: KernelFamiliesError,
    },
    #[cfg(feature = "cuda")]
    #[error("the CUDA serving device cannot be opened")]
    CudaServingDeviceNotOpened {
        #[source]
        source: Box<CudaServingDeviceError>,
    },
    #[cfg(feature = "cuda")]
    #[error("the localhost test listener cannot be bound")]
    ListenerNotBound {
        #[source]
        source: io::Error,
    },
    #[cfg(feature = "cuda")]
    #[error("the served HTTP server for {served_model_id} failed")]
    ServerFailed {
        served_model_id: &'static str,
        #[source]
        source: Box<MistServerError<Qwen4CudaBackend, LlguidanceTokenConstraintError>>,
    },
    #[cfg(feature = "cuda")]
    #[error("the served HTTP server for {served_model_id} cannot be started")]
    ServerNotStarted {
        served_model_id: &'static str,
        #[source]
        source: Box<CudaGenerationServerError>,
    },
    #[cfg(feature = "cuda")]
    #[error("the server task for {served_model_id} panicked or was cancelled")]
    ServerTaskNotJoined {
        served_model_id: &'static str,
        #[source]
        source: JoinError,
    },
    #[error("supported model {served_model_id} has no checkpoint trial")]
    SupportedModelWithoutCheckpointTrial { served_model_id: &'static str },
    #[cfg(feature = "cuda")]
    #[error("the async runtime for served trials cannot be created")]
    TokioRuntimeNotCreated {
        #[source]
        source: io::Error,
    },
    #[error("the tokenizer of {served_model_id} cannot be opened")]
    TokenizerNotOpened {
        served_model_id: &'static str,
        #[source]
        source: TokenizerError,
    },
    #[error("the checkpoint of {served_model_id} does not hold exactly one tokenizer")]
    TokenizerNotExactlyOneFile {
        served_model_id: &'static str,
        #[source]
        source: CheckpointFilePathsError,
    },
    #[error("trial {trial_name} of {served_model_id} ran past its time limit of {time_limit:?}")]
    TrialOverTimeLimit {
        served_model_id: &'static str,
        trial_name: &'static str,
        time_limit: Duration,
    },
    #[error("the thread of trial {trial_name} cannot be spawned")]
    TrialThreadNotSpawned {
        trial_name: &'static str,
        #[source]
        source: io::Error,
    },
    #[error("trials failed: {failed_trials:?}")]
    TrialsFailed { failed_trials: Vec<FailedTrial> },
}
