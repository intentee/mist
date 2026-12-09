#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleCaseSequence {
    pub first_position: u32,
    pub token_start: u32,
    pub token_count: u32,
    pub sequence_slot: u32,
}
