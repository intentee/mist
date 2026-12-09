use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum ReadyCudaEngineError {
    #[error("the capacity plan cannot be serialized for the status API")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the inference engine cannot be built")]
    EngineNotBuildable(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the inference engine cannot be planned from the capacity plan")]
    EngineNotPlanned(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine stopped while warming up")]
    EngineStoppedWhileWarmingUp(
        #[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the engine thread cannot be started")]
    EngineThreadNotStartable(
        #[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>,
    ),
}
