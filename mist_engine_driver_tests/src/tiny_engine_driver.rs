use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_engine_driver_error::TinyEngineDriverError;
use crate::tiny_engine_driver_parts::TinyEngineDriverParts;

/// # Errors
///
/// Returns the [`TinyEngineDriverError`] of a tiny engine that cannot be built or started.
pub fn tiny_engine_driver()
-> Result<EngineDriver<ReferenceBackend, LlguidanceTokenConstraint>, TinyEngineDriverError> {
    TinyEngineDriverParts::load().and_then(TinyEngineDriverParts::start)
}
