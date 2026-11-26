use axum::Router;

use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_generation_gateway_tests::tiny_byte_level_generation_gateway::tiny_byte_level_generation_gateway;
use mist_http_openai::openai_api::OpenAiApi;
use mist_token_byte_table_tests::tiny_byte_level_end_of_generation_token_ids::tiny_byte_level_end_of_generation_token_ids;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

use crate::fixture_openai_api::fixture_openai_api;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a byte-level tiny engine, generation gateway or tokenizer that cannot be created.
pub async fn tiny_byte_level_openai_api_router() -> Result<Router, TinyOpenAiApiRouterError> {
    let engine_driver = TinyEngineDriverParts::load_byte_level()
        .and_then(TinyEngineDriverParts::start)
        .map_err(TinyOpenAiApiRouterError::EngineDriverNotStarted)?;

    tiny_byte_level_generation_gateway(engine_driver.client())
        .await
        .map_err(TinyOpenAiApiRouterError::GenerationGatewayNotCreatable)
        .and_then(|generation_gateway| {
            fixture_openai_api(
                generation_gateway,
                &tiny_byte_level_tokenizer_path(),
                tiny_byte_level_end_of_generation_token_ids(),
            )
        })
        .map(OpenAiApi::into_router)
}
