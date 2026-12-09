use crate::decision_row_readout::DecisionRowReadout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WholeDecisionRow {
    pub token_ids: Vec<u32>,
    pub readout: DecisionRowReadout,
    pub shareable_token_count: usize,
}
