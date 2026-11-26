use axum::Router;

use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_serving_capacity_plan_tests::tiny_long_context_capacity_plan::tiny_long_context_capacity_plan;

use crate::tiny_openai_api_router::tiny_openai_api_router_for;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_long_context_openai_api_router() -> Result<Router, TinyOpenAiApiRouterError> {
    let engine_driver = TinyEngineDriverParts::load()
        .map(|tiny_engine_driver_parts| TinyEngineDriverParts {
            capacity_plan: tiny_long_context_capacity_plan(),
            ..tiny_engine_driver_parts
        })
        .and_then(TinyEngineDriverParts::start)
        .map_err(TinyOpenAiApiRouterError::EngineDriverNotStarted)?;

    tiny_openai_api_router_for(engine_driver).await
}
