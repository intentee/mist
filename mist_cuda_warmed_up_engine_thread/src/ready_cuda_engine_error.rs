use thiserror::Error;

use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum ReadyCudaEngineError {
    #[error("the inference engine cannot be built")]
    InferenceEngineNotBuildable(#[source] InferenceEngineError<Qwen4CudaBackendError>),
    #[error("the inference engine cannot be planned from the capacity plan")]
    InferenceEngineNotPlanned(#[source] InferenceEngineError<Qwen4CudaBackendError>),
    #[error("the engine stopped while warming up")]
    StoppedWhileWarmingUp(
        #[source] EngineThreadError<Qwen4CudaBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the engine thread cannot be started")]
    ThreadNotStartable(
        #[source] EngineThreadError<Qwen4CudaBackend, LlguidanceTokenConstraintError>,
    ),
}
