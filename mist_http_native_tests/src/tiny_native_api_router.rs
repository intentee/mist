use axum::Router;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;
use mist_generation_gateway_tests::tiny_generation_gateway::tiny_generation_gateway;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_native_api_router_error::TinyNativeApiRouterError;
use crate::tiny_status_and_generation_router::tiny_status_and_generation_router;

/// # Errors
///
/// Returns the [`TinyNativeApiRouterError`] of a tiny engine or generation gateway that cannot be created.
pub async fn tiny_native_api_router() -> Result<Router, TinyNativeApiRouterError> {
    let engine_driver =
        tiny_engine_driver().map_err(TinyNativeApiRouterError::EngineDriverNotStarted)?;

    tiny_native_api_router_for(engine_driver).await
}

/// # Errors
///
/// Returns [`TinyNativeApiRouterError::GenerationGatewayNotCreatable`] when the tiny generation gateway cannot be created.
pub async fn tiny_native_api_router_for(
    engine_driver: EngineDriver<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<Router, TinyNativeApiRouterError> {
    let engine_client = engine_driver.client();

    tiny_generation_gateway(engine_client.clone())
        .await
        .map(|generation_gateway| {
            tiny_status_and_generation_router(engine_client, generation_gateway)
        })
        .map_err(TinyNativeApiRouterError::GenerationGatewayNotCreatable)
}
