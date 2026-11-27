use crate::generation_ending::GenerationEnding;
use crate::generation_failure::GenerationFailure;

#[derive(Debug)]
pub enum GenerationOutcome<TTokenConstraintError> {
    Failed {
        failure: GenerationFailure<TTokenConstraintError>,
    },
    Finished {
        ending: GenerationEnding,
    },
}
