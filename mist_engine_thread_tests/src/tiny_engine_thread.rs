use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::tiny_engine_thread_error::TinyEngineThreadError;
use crate::tiny_engine_thread_parts::TinyEngineThreadParts;

/// # Errors
///
/// Returns the [`TinyEngineThreadError`] of a tiny engine that cannot be built or started.
pub fn tiny_engine_thread()
-> Result<EngineThread<ReferenceBackend, LlguidanceTokenConstraint>, TinyEngineThreadError> {
    TinyEngineThreadParts::load().and_then(TinyEngineThreadParts::start)
}
