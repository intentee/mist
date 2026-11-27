use crate::finite_logits::FiniteLogits;
use crate::sampler_logit_readout::SamplerLogitReadout;
use crate::token_logit::TokenLogit;

pub trait TokenSampler {
    fn logit_readout(&self) -> SamplerLogitReadout;

    fn sample(&self, logits: &FiniteLogits, sequence_position: u32) -> TokenLogit;
}
