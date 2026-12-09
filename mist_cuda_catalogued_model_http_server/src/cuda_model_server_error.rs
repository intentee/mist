use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_cuda_decision_http_server::cuda_decision_server_error::CudaDecisionServerError;
use mist_cuda_generation_http_server::cuda_generation_server_error::CudaGenerationServerError;
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum CudaModelServerError {
    #[error("the backend cannot be closed after serving")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the decision model's server cannot be started")]
    DecisionServerNotStarted(#[source] Box<CudaDecisionServerError>),
    #[error("the generation model's server cannot be started")]
    GenerationServerNotStarted(#[source] Box<CudaGenerationServerError>),
    #[error("the server ended with a failure")]
    ServerEndedWithFailure(#[source] MistServerError<CudaBackend, LlguidanceTokenConstraintError>),
}
