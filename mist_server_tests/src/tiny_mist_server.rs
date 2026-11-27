use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_generation_gateway_tests::tiny_generation_gateway::tiny_generation_gateway;
use mist_http_native_tests::tiny_status_and_generation_router::tiny_status_and_generation_router;
use mist_http_openai_tests::tiny_openai_api::tiny_openai_api;
use mist_server::mist_server::MistServer;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_mist_server_error::TinyMistServerError;

/// # Errors
///
/// Returns the [`TinyMistServerError`] of a tiny generation gateway or API that cannot be created.
pub async fn tiny_mist_server(
    engine_driver: EngineDriver<ReferenceBackend, LlguidanceTokenConstraint>,
) -> Result<MistServer<ReferenceBackend, LlguidanceTokenConstraint>, TinyMistServerError> {
    let engine_client = engine_driver.client();
    let generation_gateway = tiny_generation_gateway(engine_client.clone())
        .await
        .map_err(TinyMistServerError::GenerationGatewayNotCreatable)?;

    tiny_openai_api(Arc::clone(&generation_gateway))
        .map(|openai_api| MistServer {
            engine_driver,
            router: tiny_status_and_generation_router(engine_client, generation_gateway)
                .merge(openai_api.into_router()),
        })
        .map_err(TinyMistServerError::OpenAiApiNotCreatable)
}
