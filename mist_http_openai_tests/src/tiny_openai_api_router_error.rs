use thiserror::Error;

use mist_chat_output_splitter::chat_output_error::ChatOutputError;
use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum TinyOpenAiApiRouterError {
    #[error("the tiny tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStarted(#[source] TinyEngineThreadError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
    #[error("the tiny tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
