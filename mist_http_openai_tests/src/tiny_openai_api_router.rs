use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway::tiny_generation_gateway;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_openai_api::tiny_openai_api;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_openai_api_router() -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyOpenAiApiRouterError,
> {
    let engine_thread =
        tiny_engine_thread().map_err(TinyOpenAiApiRouterError::EngineThreadNotStarted)?;

    tiny_openai_api_router_for(engine_thread).await
}

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny generation gateway or tokenizer that cannot be created.
pub async fn tiny_openai_api_router_for(
    engine_thread: EngineThread<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyOpenAiApiRouterError,
> {
    tiny_generation_gateway(engine_thread.client())
        .await
        .map_err(TinyOpenAiApiRouterError::GenerationGatewayNotCreatable)
        .and_then(tiny_openai_api)
        .map(|openai_api| RouterAndEngineThread {
            router: openai_api.into_router(),
            engine_thread,
        })
}
