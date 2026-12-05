use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_serving_capacity_plan_tests::tiny_long_context_capacity_plan::tiny_long_context_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_openai_api_router::tiny_openai_api_router_for;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_long_context_openai_api_router() -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyOpenAiApiRouterError,
> {
    let engine_thread = TinyEngineThreadParts::load()
        .map(|tiny_engine_thread_parts| TinyEngineThreadParts {
            capacity_plan: tiny_long_context_capacity_plan(),
            ..tiny_engine_thread_parts
        })
        .and_then(TinyEngineThreadParts::start)
        .map_err(TinyOpenAiApiRouterError::EngineThreadNotStarted)?;

    tiny_openai_api_router_for(engine_thread).await
}
