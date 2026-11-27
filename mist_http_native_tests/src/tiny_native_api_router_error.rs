use thiserror::Error;

use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_generation_gateway_tests::tiny_generation_gateway_error::TinyGenerationGatewayError;

#[derive(Debug, Error)]
pub enum TinyNativeApiRouterError {
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStarted(#[source] TinyEngineThreadError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
}
