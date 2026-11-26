#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequenceReadout {
    EveryNewTokenLogits,
    FinalHiddenStates { new_token_offsets: Vec<u32> },
    LastNewTokenLogits,
    Nothing,
}
