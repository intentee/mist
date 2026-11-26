#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WholeDecisionRowReadout {
    FinalHiddenStates { token_offsets: Vec<usize> },
    LastTokenLogits,
}
