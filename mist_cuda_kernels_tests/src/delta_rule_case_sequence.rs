#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleCaseSequence {
    pub token_start: u32,
    pub token_count: u32,
    pub sequence_slot: u32,
}
