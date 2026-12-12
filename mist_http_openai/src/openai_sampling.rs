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
        let temperature = temperature.unwrap_or(0.0);

        if matches!(temperature.partial_cmp(&0.0), Some(Ordering::Equal)) {
            TokenSampling::Greedy
        } else {
            TokenSampling::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature,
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
    fn positive_temperature_uses_deterministic_defaults_for_omitted_parameters() {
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
    }
}
