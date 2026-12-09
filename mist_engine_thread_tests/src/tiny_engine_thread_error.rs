use thiserror::Error;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_backend_reference::reference_backend_error::ReferenceBackendError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;
use mist_f64_transformer_qwen3_loader::qwen3_reference_model_error::Qwen3ReferenceModelError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer_fixtures::tiny_token_byte_table_error::TinyTokenByteTableError;

#[derive(Debug, Error)]
pub enum TinyEngineThreadError {
    #[error("the tiny reference backend cannot be created")]
    BackendNotCreatable(#[source] ReferenceBackendError),
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStartable(
        #[source] EngineThreadError<ReferenceBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the tiny generation engine cannot be created")]
    EngineNotCreatable(#[source] InferenceEngineError<ReferenceBackendError>),
    #[error("the tiny generation engine cannot be planned")]
    EngineNotPlanned(#[source] InferenceEngineError<ReferenceBackendError>),
    #[error("the tiny Qwen3.5 reference model cannot be loaded")]
    ModelNotLoadable(#[source] Qwen3_5ReferenceModelError),
    #[error("the tiny Qwen3 reference model cannot be loaded")]
    Qwen3ModelNotLoadable(#[source] Qwen3ReferenceModelError),
    #[error("the tiny vocabulary cannot be loaded")]
    VocabularyNotLoadable(#[source] TinyTokenByteTableError),
}
