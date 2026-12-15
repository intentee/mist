use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;

use crate::sequence_readout_shape::SequenceReadoutShape;

#[derive(Clone, Debug, PartialEq)]
pub struct SequenceReadoutOutput {
    pub vectors: Vec<Vec<f64>>,
    pub highest_vocabulary_logits: Vec<HighestLogit>,
    pub sampled_token_logits: Vec<SampledTokenLogit>,
    pub selected_token_logit_rows: Vec<Vec<TokenLogit>>,
}

impl SequenceReadoutOutput {
    #[must_use]
    pub const fn shape(&self) -> SequenceReadoutShape {
        SequenceReadoutShape {
            vectors: self.vectors.len(),
            highest_vocabulary_logits: self.highest_vocabulary_logits.len(),
            sampled_token_logits: self.sampled_token_logits.len(),
            selected_token_logit_rows: self.selected_token_logit_rows.len(),
        }
    }
}
