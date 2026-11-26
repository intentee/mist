use crate::whole_decision_row_readout::WholeDecisionRowReadout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WholeDecisionRow {
    pub token_ids: Vec<u32>,
    pub readout: WholeDecisionRowReadout,
    pub shareable_token_count: usize,
}
