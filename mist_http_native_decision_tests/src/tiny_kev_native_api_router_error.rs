use thiserror::Error;

use mist_decision_kev_tests::tiny_kev_error::TinyKevError;
use mist_decision_over_engine_client_tests::tiny_decision_gateway_error::TinyDecisionGatewayError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum TinyKevNativeApiRouterError {
    #[error("the tiny capacity plan cannot be serialized")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the tiny Kev decision gateway cannot be started")]
    GatewayNotStartable(#[source] TinyDecisionGatewayError),
    #[error("the tiny Kev model cannot be loaded")]
    TinyKevNotLoadable(#[source] TinyKevError),
}
