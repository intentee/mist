use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway::tiny_generation_gateway;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_native_api_router_error::TinyNativeApiRouterError;
use crate::tiny_status_and_generation_router::tiny_status_and_generation_router;

/// # Errors
///
/// Returns the [`TinyNativeApiRouterError`] of a tiny engine or generation gateway that cannot be created.
pub async fn tiny_native_api_router() -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyNativeApiRouterError,
> {
    let engine_thread =
        tiny_engine_thread().map_err(TinyNativeApiRouterError::EngineThreadNotStarted)?;

    tiny_native_api_router_for(engine_thread).await
}

/// # Errors
///
/// Returns the [`TinyNativeApiRouterError`] of a tiny generation gateway that cannot be created or a tiny capacity plan that cannot be serialized.
pub async fn tiny_native_api_router_for(
    engine_thread: EngineThread<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyNativeApiRouterError,
> {
    let engine_client = engine_thread.client();

    tiny_generation_gateway(engine_client.clone())
        .await
        .map_err(TinyNativeApiRouterError::GenerationGatewayNotCreatable)
        .and_then(|generation_gateway| {
            tiny_status_and_generation_router(engine_client, generation_gateway)
                .map_err(TinyNativeApiRouterError::CapacityPlanNotSerializable)
        })
        .map(|router| RouterAndEngineThread {
            router,
            engine_thread,
        })
}
