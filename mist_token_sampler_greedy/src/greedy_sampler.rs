use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::sampler_logit_readout::SamplerLogitReadout;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GreedySampler;

impl TokenSampler for GreedySampler {
    fn logit_readout(&self) -> SamplerLogitReadout {
        SamplerLogitReadout::HighestAllowedLogit
    }

    fn sample(&self, logits: &FiniteLogits, _sequence_position: u32) -> TokenLogit {
        logits.highest()
    }
}

#[cfg(test)]
mod tests {
    use mist_token_sampler::finite_logits::FiniteLogits;
    use mist_token_sampler::token_sampler::TokenSampler;

    use super::GreedySampler;

    #[test]
    fn highest_logit_is_sampled() {
        assert_eq!(
            GreedySampler
                .sample(&FiniteLogits::new(vec![0.1, 2.0, -1.0]).unwrap(), 0)
                .token_id,
            1
        );
    }

    #[test]
    fn tie_goes_to_the_lowest_token_id() {
        assert_eq!(
            GreedySampler
                .sample(&FiniteLogits::new(vec![0.1, 2.0, 2.0]).unwrap(), 0)
                .token_id,
            1
        );
    }
}
