use thiserror::Error;

use mist_engine_driver_tests::tiny_engine_driver_error::TinyEngineDriverError;
use mist_generation_gateway_tests::tiny_generation_gateway_error::TinyGenerationGatewayError;

#[derive(Debug, Error)]
pub enum TinyNativeApiRouterError {
    #[error("the tiny engine driver cannot be started")]
    EngineDriverNotStarted(#[source] TinyEngineDriverError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
}
