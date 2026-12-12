use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_generation_over_engine_client_fixtures::tiny_byte_level_generation_gateway::tiny_byte_level_generation_gateway;
use mist_http_native_generation::native_generation_api::NativeGenerationApi;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_http_openai_tests::tiny_byte_level_openai_api::tiny_byte_level_openai_api;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_mist_server_error::TinyMistServerError;

/// # Errors
///
/// Returns the [`TinyMistServerError`] of a byte-level generation gateway or OpenAI-compatible API that cannot be created.
pub async fn tiny_byte_level_mist_server(
    engine_thread: EngineThread<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<MistServer<ReferenceBackend, LlguidanceTokenConstraint>, TinyMistServerError> {
    let generation_gateway = tiny_byte_level_generation_gateway(engine_thread.client())
        .await
        .map_err(TinyMistServerError::GenerationGatewayNotCreatable)?;

    tiny_byte_level_openai_api(Arc::clone(&generation_gateway))
        .map_err(TinyMistServerError::OpenAiApiNotCreatable)
        .map(|openai_api| MistServer {
            engine_thread,
            capacity_plan: tiny_byte_level_capacity_plan(),
            model_api_router: NativeGenerationApi { generation_gateway }
                .into_router()
                .merge(openai_api.into_router()),
        })
}
