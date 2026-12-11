use crate::generation_event::GenerationEvent;

#[derive(Debug)]
pub struct EngineStepEvents<TTokenConstraintError> {
    pub generation_events: Vec<GenerationEvent<TTokenConstraintError>>,
}
