use axum::Router;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;
use mist_generation_gateway_tests::tiny_generation_gateway::tiny_generation_gateway;
use mist_http_openai::openai_api::OpenAiApi;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_openai_api::tiny_openai_api;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_openai_api_router() -> Result<Router, TinyOpenAiApiRouterError> {
    let engine_driver =
        tiny_engine_driver().map_err(TinyOpenAiApiRouterError::EngineDriverNotStarted)?;

    tiny_openai_api_router_for(engine_driver).await
}

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny generation gateway or tokenizer that cannot be created.
pub async fn tiny_openai_api_router_for(
    engine_driver: EngineDriver<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<Router, TinyOpenAiApiRouterError> {
    tiny_generation_gateway(engine_driver.client())
        .await
        .map_err(TinyOpenAiApiRouterError::GenerationGatewayNotCreatable)
        .and_then(tiny_openai_api)
        .map(OpenAiApi::into_router)
}
