use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway::tiny_generation_gateway;
use mist_http_native_tests::tiny_status_and_generation_router::tiny_status_and_generation_router;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_http_openai_tests::tiny_openai_api::tiny_openai_api;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_mist_server_error::TinyMistServerError;

/// # Errors
///
/// Returns the [`TinyMistServerError`] of a tiny generation gateway or API that cannot be created, or of a tiny capacity plan that cannot be serialized.
pub async fn tiny_mist_server(
    engine_thread: EngineThread<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<MistServer<ReferenceBackend, LlguidanceTokenConstraint>, TinyMistServerError> {
    let engine_client = engine_thread.client();
    let generation_gateway = tiny_generation_gateway(engine_client.clone())
        .await
        .map_err(TinyMistServerError::GenerationGatewayNotCreatable)?;

    tiny_openai_api(Arc::clone(&generation_gateway))
        .map_err(TinyMistServerError::OpenAiApiNotCreatable)
        .and_then(|openai_api| {
            tiny_status_and_generation_router(engine_client, generation_gateway)
                .map_err(TinyMistServerError::CapacityPlanNotSerializable)
                .map(|router| MistServer {
                    engine_thread,
                    router: router.merge(openai_api.into_router()),
                })
        })
}
