use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_generation_over_engine_client_fixtures::tiny_byte_level_generation_gateway::tiny_byte_level_generation_gateway;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_fixtures::tiny_byte_level_end_of_generation_token_ids::tiny_byte_level_end_of_generation_token_ids;
use mist_tokenizer_fixtures::tiny_byte_level_token_byte_table::tiny_byte_level_token_byte_table;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

use crate::fixture_openai_api::fixture_openai_api;
use crate::scripted_byte_level_backend::ScriptedByteLevelBackend;
use crate::tiny_openai_api_router_error::TinyOpenAiApiRouterError;

/// # Errors
///
/// Returns the [`TinyOpenAiApiRouterError`] of a scripted byte-level engine, generation gateway, or tokenizer that cannot be created.
pub async fn scripted_byte_level_openai_api_router(
    scripted_token_ids: Vec<u32>,
) -> Result<
    RouterAndEngineThread<EngineThread<ScriptedByteLevelBackend, LlguidanceTokenConstraint>>,
    TinyOpenAiApiRouterError,
> {
    let token_byte_table = tiny_byte_level_token_byte_table()
        .map_err(TinyOpenAiApiRouterError::ScriptedVocabularyNotLoadable)?;
    let backend = ScriptedByteLevelBackend::new(
        scripted_token_ids,
        Arc::new(token_byte_table.vocabulary_token_ids()),
    );
    let backend_profile = tiny_byte_level_backend_profile();
    let capacity_plan = tiny_byte_level_capacity_plan();
    let engine_plan = InferenceEnginePlan::new(&capacity_plan, &backend_profile)
        .map_err(TinyOpenAiApiRouterError::ScriptedEngineNotPlanned)?;
    let engine = InferenceEngine::new(backend, &engine_plan)
        .map_err(TinyOpenAiApiRouterError::ScriptedEngineNotCreatable)?;
    let engine_thread = EngineThread::start(
        engine,
        EngineWarmup::Generation(greedy_generation_request(vec![1], NonZeroUsize::MIN)),
    )
    .map_err(TinyOpenAiApiRouterError::ScriptedEngineThreadNotStartable)?;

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
