use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_decision_over_engine_client_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_engine_thread::engine_thread::EngineThread;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_http_native_decision::native_decision_api::NativeDecisionApi;
use mist_http_test_client::router_and_engine_thread::RouterAndEngineThread;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_kev_native_api_router_error::TinyKevNativeApiRouterError;

/// # Errors
///
/// Returns the [`TinyKevNativeApiRouterError`] of a tiny capacity plan that cannot be serialized, or of a tiny Kev engine that cannot be loaded or whose gateway cannot be started.
pub async fn tiny_kev_native_api_router() -> Result<
    RouterAndEngineThread<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>>,
    TinyKevNativeApiRouterError,
> {
    let capacity_plan_json = tiny_byte_level_capacity_plan()
        .json()
        .map_err(TinyKevNativeApiRouterError::CapacityPlanNotSerializable)?;
    let TinyDecisionGateway {
        engine_thread,
        decision_gateway,
    } = TinyDecisionGateway::start(
        tiny_kev_decision_engine().map_err(TinyKevNativeApiRouterError::TinyKevNotLoadable)?,
    )
    .await
    .map_err(TinyKevNativeApiRouterError::GatewayNotStartable)?;

    Ok(RouterAndEngineThread {
        router: NativeStatusApi {
            engine_client: decision_gateway.engine_client.clone(),
            capacity_plan_json,
        }
        .into_router()
        .merge(NativeDecisionApi { decision_gateway }.into_router()),
        engine_thread,
    })
}
