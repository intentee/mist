use thiserror::Error;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum TinyDecisionGatewayError {
    #[error("the tiny decision engine stopped while warming up")]
    DriverNotReady(#[source] EngineDriverError<ReferenceBackend, LlguidanceTokenConstraintError>),
    #[error("the tiny decision engine driver cannot be started")]
    DriverNotStartable(
        #[source] EngineDriverError<ReferenceBackend, LlguidanceTokenConstraintError>,
    ),
}
