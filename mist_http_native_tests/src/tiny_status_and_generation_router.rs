use std::sync::Arc;

use axum::Router;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_client::engine_client::EngineClient;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_http_native_generation::native_generation_api::NativeGenerationApi;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

/// # Errors
///
/// Returns the [`CapacityPlanError`] of a tiny capacity plan that cannot be serialized.
pub fn tiny_status_and_generation_router(
    engine_client: EngineClient<ReferenceBackend, LlguidanceTokenConstraint>,
    generation_gateway: Arc<GenerationGateway<ReferenceBackend, LlguidanceTokenConstraintFactory>>,
) -> Result<Router, CapacityPlanError> {
    tiny_capacity_plan().json().map(|capacity_plan_json| {
        NativeStatusApi {
            engine_client,
            capacity_plan_json,
        }
        .into_router()
        .merge(NativeGenerationApi { generation_gateway }.into_router())
    })
}
