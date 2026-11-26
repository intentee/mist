use thiserror::Error;

use mist_generation_gateway_tests::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_http_openai_tests::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

#[derive(Debug, Error)]
pub enum TinyMistServerError {
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
    #[error("the tiny OpenAI-compatible API cannot be created")]
    OpenAiApiNotCreatable(#[source] TinyOpenAiApiRouterError),
}
