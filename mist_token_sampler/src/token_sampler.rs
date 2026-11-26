use crate::finite_logits::FiniteLogits;
use crate::token_logit::TokenLogit;

pub trait TokenSampler {
    fn sample(&self, logits: &FiniteLogits, sequence_position: u32) -> TokenLogit;
}
