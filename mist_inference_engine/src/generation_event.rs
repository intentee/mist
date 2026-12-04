use crate::generation_id::GenerationId;
use crate::generation_outcome::GenerationOutcome;
use crate::output_token::OutputToken;

#[derive(Debug)]
pub enum GenerationEvent<TTokenConstraintError> {
    Ended {
        generation_id: GenerationId,
        outcome: GenerationOutcome<TTokenConstraintError>,
    },
    TokenGenerated {
        generation_id: GenerationId,
        output_token: OutputToken,
    },
}
