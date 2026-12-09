use crate::decision_row_readout::DecisionRowReadout;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DecisionRow {
    pub suffix_token_ids: Vec<u32>,
    pub readout: DecisionRowReadout,
}
