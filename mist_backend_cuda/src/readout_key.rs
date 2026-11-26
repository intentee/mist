#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ReadoutKey {
    pub sequence_index: usize,
    pub request_index: usize,
}
