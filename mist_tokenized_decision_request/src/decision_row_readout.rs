#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum DecisionRowReadout {
    FinalHiddenStates { row_token_offsets: Vec<usize> },
    LastTokenLogits,
}
