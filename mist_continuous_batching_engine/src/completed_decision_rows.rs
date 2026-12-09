use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

use crate::decision_id::DecisionId;

#[derive(Debug)]
pub struct CompletedDecisionRows {
    pub decision_id: DecisionId,
    pub row_readout_vectors: Vec<DecisionRowReadoutVectors>,
}
