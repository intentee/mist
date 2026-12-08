use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum LoadedCudaEngineError {
    #[error("the CUDA backend's capacity cannot be planned in its reserved device memory")]
    BackendCapacityNotPlanned(#[source] CudaBackendError),
    #[error("the CUDA backend cannot reserve its device memory")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error("the CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] CudaBackendError),
    #[error(
        "the capacity plan's KV page count is zero or exceeds the CUDA backend's 32-bit page indices"
    )]
    CacheCapacityNotDerived(#[source] CudaBackendError),
    #[error("the capacity plan cannot be serialized for the status API")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the model's embedding rows do not fit usize")]
    EmbeddingRowsExceedUsize(#[source] TryFromIntError),
    #[error("the inference engine cannot be built")]
    EngineNotBuildable(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the inference engine cannot be planned from the capacity plan")]
    EngineNotPlanned(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine cannot be started")]
    EngineNotStartable(#[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the engine stopped while warming up")]
    EngineStoppedWhileWarmingUp(
        #[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>,
    ),
    #[error(
        "the step capacity of the CUDA backend cannot be derived from the model's declared context"
    )]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the token byte table cannot be read from the tokenizer")]
    TokenByteTableNotReadable(#[source] TokenByteTableError),
}
