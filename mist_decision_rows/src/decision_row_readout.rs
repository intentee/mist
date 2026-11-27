#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionRowReadout {
    FinalHiddenStates { row_token_offsets: Vec<usize> },
    LastTokenLogits,
}
