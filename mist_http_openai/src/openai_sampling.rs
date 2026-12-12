use std::cmp::Ordering;
use std::num::NonZeroU32;

use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenAiSampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
}

impl OpenAiSampling {
    #[must_use]
    pub fn token_sampling(self) -> TokenSampling {
        let Self {
            temperature,
            top_p,
            top_k,
            seed,
        } = self;

        if let Some(top_p) = top_p
            && (!top_p.is_finite() || top_p <= 0.0 || top_p > 1.0)
        {
            return TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature: 1.0,
                    top_k: NonZeroU32::MAX,
                    top_p,
                    seed: 0,
                },
            };
        }

        let effective_temperature = match temperature {
            Some(temperature) => temperature,
            None if top_p.is_some() || top_k.is_some() => 1.0,
            None => 0.0,
        };

        if matches!(
            effective_temperature.partial_cmp(&0.0),
            Some(Ordering::Equal)
        ) {
            TokenSampling::Greedy
        } else {
            TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature: effective_temperature,
                    top_k: top_k.unwrap_or(NonZeroU32::MAX),
                    top_p: top_p.unwrap_or(1.0),
                    seed: seed.unwrap_or(0),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_generation_over_engine_client::token_sampling::TokenSampling;
    use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

    use super::OpenAiSampling;

    #[test]
    fn omitted_or_zero_temperature_selects_greedy_decoding() {
        assert_eq!(
            OpenAiSampling {
                temperature: None,
                top_p: None,
                top_k: None,
                seed: None,
            }
            .token_sampling(),
            TokenSampling::Greedy
        );
        assert_eq!(
            OpenAiSampling {
                temperature: Some(0.0),
                top_p: Some(1.0),
                top_k: None,
                seed: Some(7),
            }
            .token_sampling(),
            TokenSampling::Greedy
        );
    }

    #[test]
    fn positive_temperature_or_explicit_top_p_uses_deterministic_defaults() {
        assert_eq!(
            OpenAiSampling {
                temperature: Some(0.7),
                top_p: Some(0.9),
                top_k: None,
                seed: None,
            }
            .token_sampling(),
            TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature: 0.7,
                    top_k: NonZeroU32::MAX,
                    top_p: 0.9,
                    seed: 0,
                },
            }
        );
        assert_eq!(
            OpenAiSampling {
                temperature: None,
                top_p: Some(0.9),
                top_k: None,
                seed: None,
            }
            .token_sampling(),
            TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature: 1.0,
                    top_k: NonZeroU32::MAX,
                    top_p: 0.9,
                    seed: 0,
                },
            }
        );
    }

    #[test]
    fn invalid_top_p_is_forwarded_for_rejection_even_at_zero_temperature() {
        assert_eq!(
            OpenAiSampling {
                temperature: Some(0.0),
                top_p: Some(-1.0),
                top_k: None,
                seed: None,
            }
            .token_sampling(),
            TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature: 1.0,
                    top_k: NonZeroU32::MAX,
                    top_p: -1.0,
                    seed: 0,
                },
            }
        );
    }
}
