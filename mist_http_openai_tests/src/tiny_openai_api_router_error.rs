use std::convert::Infallible;

use thiserror::Error;

use mist_chat_output_splitter::chat_output_error::ChatOutputError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_fixtures::tiny_token_byte_table_error::TinyTokenByteTableError;

use crate::scripted_byte_level_backend::ScriptedByteLevelBackend;

#[derive(Debug, Error)]
pub enum TinyOpenAiApiRouterError {
    #[error("the tiny tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStarted(#[source] TinyEngineThreadError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
    #[error("the scripted generation engine cannot be created")]
    ScriptedEngineNotCreatable(#[source] InferenceEngineError<Infallible>),
    #[error("the scripted generation engine cannot be planned")]
    ScriptedEngineNotPlanned(#[source] InferenceEngineError<Infallible>),
    #[error("the scripted engine thread cannot be started")]
    ScriptedEngineThreadNotStartable(
        #[source] EngineThreadError<ScriptedByteLevelBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the scripted vocabulary cannot be loaded")]
    ScriptedVocabularyNotLoadable(#[source] TinyTokenByteTableError),
    #[error("the tiny tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
