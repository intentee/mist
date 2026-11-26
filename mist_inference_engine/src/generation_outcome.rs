use crate::finish_reason::FinishReason;
use crate::generation_failure::GenerationFailure;

#[derive(Debug)]
pub enum GenerationOutcome<TTokenConstraintError> {
    Failed {
        failure: GenerationFailure<TTokenConstraintError>,
    },
    Finished {
        finish_reason: FinishReason,
    },
}
