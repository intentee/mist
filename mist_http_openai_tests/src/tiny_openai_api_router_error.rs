use thiserror::Error;

use mist_chat_output::chat_output_error::ChatOutputError;
use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_generation_gateway_tests::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_json::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum TinyOpenAiApiRouterError {
    #[error("the tiny tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStarted(#[source] TinyEngineThreadError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
    #[error("the tokenizer fixture cannot be read")]
    TokenizerJsonNotReadable(#[source] TokenizerJsonError),
    #[error("the tiny tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
