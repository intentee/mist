use crate::completed_decision_rows::CompletedDecisionRows;
use crate::generation_event::GenerationEvent;

#[derive(Debug)]
pub struct EngineStepEvents<TTokenConstraintError> {
    pub completed_decision_rows: Vec<CompletedDecisionRows>,
    pub generation_events: Vec<GenerationEvent<TTokenConstraintError>>,
}
