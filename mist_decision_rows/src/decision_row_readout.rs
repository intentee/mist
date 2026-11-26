#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionRowReadout {
    FinalHiddenStates { suffix_token_offsets: Vec<usize> },
    LastTokenLogits,
}
