use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CudaGenerationServerError {
    #[error("the CUDA backend profile of the model cannot be computed")]
    BackendProfileNotComputable(#[source] CudaBackendError),
    #[error("the CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] CudaBackendError),
    #[error("the model does not fit the device")]
    CapacityPlanNotFitting(#[source] CapacityPlanError),
    #[error("an end-of-generation token of the model is not one token of its vocabulary")]
    EndOfGenerationTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the inference engine cannot be built")]
    EngineNotBuildable(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine finished warming up as {readiness:?}, not ready")]
    EngineNotReady { readiness: EngineReadiness },
    #[error("the engine cannot be started")]
    EngineNotStartable(#[source] EngineDriverError<CudaBackend>),
    #[error("the grammar compiler cannot be created for the vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the model's embedding rows do not fit usize")]
    EmbeddingRowsExceedUsize(#[source] TryFromIntError),
    #[error("the model states no end-of-generation token")]
    NoEndOfGenerationToken,
    #[error("the token byte table cannot be read from the tokenizer")]
    TokenByteTableNotReadable(#[source] TokenByteTableError),
    #[error("the tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
