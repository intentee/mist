/// Output row counts expected or returned per readout channel for one sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceReadoutShape {
    pub vectors: usize,
    pub highest_vocabulary_logits: usize,
    pub sampled_token_logits: usize,
    pub selected_token_logit_rows: usize,
}
