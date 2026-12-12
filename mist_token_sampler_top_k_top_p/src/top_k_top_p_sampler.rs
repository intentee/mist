use std::num::NonZeroUsize;

use mist_philox::philox4x32_10::Philox4x32_10;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::sampler_logit_readout::SamplerLogitReadout;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;

use crate::top_k_top_p_parameters::TopKTopPParameters;
use crate::top_k_top_p_sampler_error::TopKTopPSamplerError;

#[derive(Clone, Copy, Debug, PartialEq)]
struct WeightedToken {
    token_logit: TokenLogit,
    weight: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKTopPSampler {
    parameters: TopKTopPParameters,
    spec: TopKTopPSpec,
    kept_token_count: NonZeroUsize,
    generator: Philox4x32_10,
}

impl TopKTopPSampler {
    /// Constructs a sampler directly from an already-validated [`TopKTopPSpec`].
    #[must_use]
    pub fn from_spec(spec: TopKTopPSpec) -> Self {
        let [first, second, third, fourth, fifth, sixth, seventh, eighth] =
            spec.seed().to_le_bytes();
        let parameters = TopKTopPParameters {
            temperature: spec.temperature(),
            top_k: spec.top_k(),
            top_p: spec.top_p(),
            seed: spec.seed(),
        };
        let kept_token_count =
            NonZeroUsize::MIN.saturating_add((spec.top_k().get() as usize).saturating_sub(1));

        Self {
            parameters,
            spec,
            kept_token_count,
            generator: Philox4x32_10::new([
                u32::from_le_bytes([first, second, third, fourth]),
                u32::from_le_bytes([fifth, sixth, seventh, eighth]),
            ]),
        }
    }

    /// # Errors
    ///
    /// Returns [`TopKTopPSamplerError::TemperatureOutOfRange`] or [`TopKTopPSamplerError::TopPOutOfRange`] for parameters that define no distribution.
    pub fn new(parameters: TopKTopPParameters) -> Result<Self, TopKTopPSamplerError> {
        let TopKTopPParameters {
            temperature,
            top_k,
            top_p,
            seed,
        } = parameters;

        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(TopKTopPSamplerError::TemperatureOutOfRange { temperature });
        }

        let spec = TopKTopPSpec::new(temperature, top_k, top_p, seed)
            .ok_or(TopKTopPSamplerError::TopPOutOfRange { top_p })?;

        let [first, second, third, fourth, fifth, sixth, seventh, eighth] =
            parameters.seed.to_le_bytes();

        NonZeroUsize::try_from(parameters.top_k)
            .map(|kept_token_count| Self {
                parameters,
                spec,
                kept_token_count,
                generator: Philox4x32_10::new([
                    u32::from_le_bytes([first, second, third, fourth]),
                    u32::from_le_bytes([fifth, sixth, seventh, eighth]),
                ]),
            })
            .map_err(TopKTopPSamplerError::TopKExceedsUsize)
    }

    fn uniform_draw(&self, sequence_position: u32) -> f64 {
        let [draw, ..] = self.generator.block([sequence_position, 0, 0, 0]);

        f64::from(draw) / (f64::from(u32::MAX) + 1.0)
    }
}

impl TokenSampler for TopKTopPSampler {
    fn logit_readout(&self) -> SamplerLogitReadout {
        SamplerLogitReadout::TopKTopPSampled(self.spec)
    }

    fn sample(&self, logits: &FiniteLogits, sequence_position: u32) -> TokenLogit {
        let TopKTopPParameters {
            temperature, top_p, ..
        } = self.parameters;
        let ranking = |TokenLogit {
                           token_id: left_token_id,
                           logit: left_logit,
                       }: &TokenLogit,
                       TokenLogit {
                           token_id: right_token_id,
                           logit: right_logit,
                       }: &TokenLogit| {
            right_logit
                .total_cmp(left_logit)
                .then(left_token_id.cmp(right_token_id))
        };
        let mut ranked: Vec<TokenLogit> = logits.token_logits().collect();
        let kept_token_count = self.kept_token_count.get();

        if kept_token_count < ranked.len() {
            ranked.select_nth_unstable_by(kept_token_count, ranking);
            ranked.truncate(kept_token_count);
        }

        ranked.sort_by(ranking);

        let fallback_token = logits.first();
        let highest_ranked = ranked.first().copied().unwrap_or(fallback_token);
        let weighted: Vec<WeightedToken> = ranked
            .into_iter()
            .map(|token_logit| WeightedToken {
                token_logit,
                weight: ((token_logit.logit - highest_ranked.logit) / temperature).exp(),
            })
            .collect();
        let total: f64 = weighted
            .iter()
            .map(|&WeightedToken { weight, .. }| weight)
            .sum();
        let nucleus_mass = top_p * total;
        let mut preceding = 0.0;
        let nucleus: Vec<WeightedToken> = weighted
            .into_iter()
            .take_while(|&WeightedToken { weight, .. }| {
                let inside = preceding < nucleus_mass;

                preceding += weight;

                inside
            })
            .collect();
        let nucleus_total: f64 = nucleus
            .iter()
            .map(|&WeightedToken { weight, .. }| weight)
            .sum();
        let target = self.uniform_draw(sequence_position) * nucleus_total;
        let chosen = nucleus
            .iter()
            .scan(0.0, |cumulative, &WeightedToken { weight, .. }| {
                *cumulative += weight;

                Some(*cumulative)
            })
            .take_while(|cumulative| *cumulative <= target)
            .count();

        nucleus
            .get(chosen)
            .map_or(highest_ranked, |&WeightedToken { token_logit, .. }| {
                token_logit
            })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;

    use mist_token_sampler::finite_logits::FiniteLogits;
    use mist_token_sampler::token_sampler::TokenSampler;

    use super::TopKTopPSampler;
    use crate::top_k_top_p_parameters::TopKTopPParameters;
    use crate::top_k_top_p_sampler_error::TopKTopPSamplerError;

    fn parameters(top_k: u32, top_p: f64) -> TopKTopPParameters {
        TopKTopPParameters {
            temperature: 1.0,
            top_k: NonZeroU32::new(top_k).unwrap(),
            top_p,
            seed: 7,
        }
    }

    fn sampled_tokens(parameters: TopKTopPParameters, logits: Vec<f64>) -> Vec<u32> {
        let sampler = TopKTopPSampler::new(parameters).unwrap();
        let logits = FiniteLogits::new(logits).unwrap();

        (0..64)
            .map(|sequence_position| sampler.sample(&logits, sequence_position).token_id)
            .collect()
    }

    #[test]
    fn top_k_of_one_always_samples_the_highest_logit() {
        assert_eq!(
            sampled_tokens(parameters(1, 1.0), vec![0.0, 1.0, 0.5]),
            vec![1; 64]
        );
    }

    #[test]
    fn top_p_excludes_the_unlikely_tail() {
        assert_eq!(
            sampled_tokens(parameters(3, 0.5), vec![10.0, 0.0, 0.0]),
            vec![0; 64]
        );
    }

    #[test]
    fn equally_likely_tokens_are_both_sampled() {
        assert_eq!(
            sampled_tokens(parameters(2, 1.0), vec![0.0, 0.0])
                .into_iter()
                .collect::<BTreeSet<u32>>(),
            BTreeSet::from([0, 1])
        );
    }

    #[test]
    fn same_seed_and_sequence_positions_sample_the_same_tokens() {
        assert_eq!(
            sampled_tokens(parameters(4, 0.9), vec![0.3, 0.2, 0.1, 0.0]),
            sampled_tokens(parameters(4, 0.9), vec![0.3, 0.2, 0.1, 0.0])
        );
    }

    #[test]
    fn temperature_that_is_not_positive_is_rejected() {
        assert!(matches!(
            TopKTopPSampler::new(TopKTopPParameters {
                temperature: 0.0,
                ..parameters(1, 1.0)
            }),
            Err(TopKTopPSamplerError::TemperatureOutOfRange { .. })
        ));
    }

    #[test]
    fn top_p_of_zero_is_rejected() {
        assert!(matches!(
            TopKTopPSampler::new(parameters(1, 0.0)),
            Err(TopKTopPSamplerError::TopPOutOfRange { .. })
        ));
    }

    #[test]
    fn subnormal_and_extreme_temperatures_sample_without_panicking() {
        for temperature in [1e-308, f64::MIN_POSITIVE, 1e-12] {
            assert_eq!(
                sampled_tokens(
                    TopKTopPParameters {
                        temperature,
                        ..parameters(3, 0.9)
                    },
                    vec![10.0, 20.0, 15.0],
                ),
                vec![1; 64]
            );
            assert_eq!(
                sampled_tokens(
                    TopKTopPParameters {
                        temperature,
                        ..parameters(3, 1.0)
                    },
                    vec![10.0, 20.0, 20.0],
                )
                .into_iter()
                .collect::<BTreeSet<u32>>(),
                BTreeSet::from([1, 2])
            );
        }

        assert_eq!(
            sampled_tokens(
                TopKTopPParameters {
                    temperature: f64::MAX,
                    ..parameters(3, 1.0)
                },
                vec![-100.0, 0.0, 100.0],
            )
            .into_iter()
            .collect::<BTreeSet<u32>>(),
            BTreeSet::from([0, 1, 2])
        );
    }
}
