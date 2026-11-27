use mist_token_sampler::highest_logit::HighestLogit;

use crate::sequence_readout_shape::SequenceReadoutShape;

#[derive(Clone, Debug, PartialEq)]
pub struct SequenceReadoutOutput {
    pub vectors: Vec<Vec<f64>>,
    pub highest_vocabulary_logits: Vec<HighestLogit>,
}

impl SequenceReadoutOutput {
    #[must_use]
    pub const fn shape(&self) -> SequenceReadoutShape {
        SequenceReadoutShape {
            vector_count: self.vectors.len(),
            highest_vocabulary_logit_count: self.highest_vocabulary_logits.len(),
        }
    }
}
