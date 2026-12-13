#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpeculativeVerificationCommit {
    pub sequence_slot: u32,
    pub confirmed_token_count: u32,
}
