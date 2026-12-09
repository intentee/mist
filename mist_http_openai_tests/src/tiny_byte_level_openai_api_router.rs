use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_generation_over_engine_client_fixtures::tiny_byte_level_generation_gateway::tiny_byte_level_generation_gateway;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_fixtures::tiny_byte_level_end_of_generation_token_ids::tiny_byte_level_end_of_generation_token_ids;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

use crate::fixture_openai_api::fixture_openai_api;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a byte-level tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_byte_level_openai_api_router() -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyOpenAiApiRouterError,
> {
    let engine_thread = TinyEngineThreadParts::load_byte_level()
        .and_then(TinyEngineThreadParts::start)
        .map_err(TinyOpenAiApiRouterError::EngineThreadNotStarted)?;

    tiny_byte_level_generation_gateway(engine_thread.client())
        .await
        .map_err(TinyOpenAiApiRouterError::GenerationGatewayNotCreatable)
        .and_then(|generation_gateway| {
            fixture_openai_api(
                generation_gateway,
                &tiny_byte_level_tokenizer_path(),
                tiny_byte_level_end_of_generation_token_ids()
                    .all_token_ids()
                    .clone(),
            )
        })
        .map(|openai_api| RouterAndEngineThread {
            router: openai_api.into_router(),
            engine_thread,
        })
}
