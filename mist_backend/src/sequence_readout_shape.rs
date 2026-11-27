#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceReadoutShape {
    pub vector_count: usize,
    pub highest_vocabulary_logit_count: usize,
}
