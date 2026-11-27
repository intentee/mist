use thiserror::Error;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum TinyDecisionGatewayError {
    #[error("the tiny decision engine stopped while warming up")]
    EngineThreadNotReady(
        #[source] EngineThreadError<ReferenceBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the tiny decision engine thread cannot be started")]
    EngineThreadNotStartable(
        #[source] EngineThreadError<ReferenceBackend, LlguidanceTokenConstraintError>,
    ),
}
