use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;

use crate::decision_id::DecisionId;
use crate::generated_token::GeneratedToken;
use crate::generation_id::GenerationId;
use crate::generation_outcome::GenerationOutcome;

#[derive(Debug)]
pub enum EngineEvent<TTokenConstraintError> {
    DecisionRowsCompleted {
        decision_id: DecisionId,
        row_readout_vectors: Vec<DecisionRowReadoutVectors>,
    },
    Ended {
        generation_id: GenerationId,
        outcome: GenerationOutcome<TTokenConstraintError>,
    },
    TokenGenerated {
        generation_id: GenerationId,
        generated_token: GeneratedToken,
    },
}
