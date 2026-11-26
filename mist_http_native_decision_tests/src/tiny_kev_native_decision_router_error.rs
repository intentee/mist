use thiserror::Error;

use mist_decision_gateway_tests::tiny_decision_gateway_error::TinyDecisionGatewayError;
use mist_decision_kev_tests::tiny_kev_error::TinyKevError;

#[derive(Debug, Error)]
pub enum TinyKevNativeDecisionRouterError {
    #[error("the tiny Kev decision gateway cannot be started")]
    GatewayNotStartable(#[source] TinyDecisionGatewayError),
    #[error("the tiny Kev model cannot be loaded")]
    TinyKevNotLoadable(#[source] TinyKevError),
}
