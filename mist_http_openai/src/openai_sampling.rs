use std::cmp::Ordering;
use std::error::Error;
use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

use crate::openai_api_error::OpenAiApiError;
use crate::sampling_parameter::SamplingParameter;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenAiSampling {
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
}

impl OpenAiSampling {
    /// # Errors
    ///
    /// Returns [`OpenAiApiError::SamplingParametersWithGreedyDecoding`] naming every sampling parameter given with a zero temperature, or [`OpenAiApiError::SamplingParametersMissing`] naming every one missing with a positive temperature.
    pub fn token_sampling<
        TBackend: Backend<Error: 'static>,
        TCompilerError: Error + 'static,
        TConstraintError: Error,
        TRendererError: Error + 'static,
    >(
        self,
    ) -> Result<
        TokenSampling,
        OpenAiApiError<TBackend, TCompilerError, TConstraintError, TRendererError>,
    > {
        let Self {
            temperature,
            top_p,
            top_k,
            seed,
        } = self;

        if matches!(temperature.partial_cmp(&0.0), Some(Ordering::Equal)) {
            let parameters: Vec<SamplingParameter> = [
                top_p.and(Some(SamplingParameter::TopP)),
                top_k.and(Some(SamplingParameter::TopK)),
                seed.and(Some(SamplingParameter::Seed)),
            ]
            .into_iter()
            .flatten()
            .collect();

            if parameters.is_empty() {
                Ok(TokenSampling::Greedy)
            } else {
                Err(OpenAiApiError::SamplingParametersWithGreedyDecoding { parameters })
            }
        } else {
            top_p
                .and_then(|top_p| {
                    top_k.and_then(|top_k| {
                        seed.map(|seed| TokenSampling::TopKTopP {
                            parameters: TopKTopPParameters {
                                temperature,
                                top_k,
                                top_p,
                                seed,
                            },
                        })
                    })
                })
                .ok_or_else(|| OpenAiApiError::SamplingParametersMissing {
                    parameters: [
                        top_p.is_none().then_some(SamplingParameter::TopP),
                        top_k.is_none().then_some(SamplingParameter::TopK),
                        seed.is_none().then_some(SamplingParameter::Seed),
                    ]
                    .into_iter()
                    .flatten()
                    .collect(),
                })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use mist_backend_reference::reference_backend::ReferenceBackend;

    use super::OpenAiSampling;
    use crate::openai_api_error::OpenAiApiError;
    use crate::sampling_parameter::SamplingParameter;

    #[test]
    fn every_sampling_parameter_given_with_greedy_decoding_is_named() {
        assert!(matches!(
            OpenAiSampling {
                temperature: 0.0,
                top_p: Some(0.5),
                top_k: None,
                seed: Some(7),
            }
            .token_sampling::<ReferenceBackend, Infallible, Infallible, Infallible>(),
            Err(OpenAiApiError::SamplingParametersWithGreedyDecoding { parameters })
                if parameters == [SamplingParameter::TopP, SamplingParameter::Seed]
        ));
    }

    #[test]
    fn every_sampling_parameter_missing_with_a_positive_temperature_is_named() {
        assert!(matches!(
            OpenAiSampling {
                temperature: 1.0,
                top_p: Some(0.9),
                top_k: None,
                seed: None,
            }
            .token_sampling::<ReferenceBackend, Infallible, Infallible, Infallible>(),
            Err(OpenAiApiError::SamplingParametersMissing { parameters })
                if parameters == [SamplingParameter::TopK, SamplingParameter::Seed]
        ));
    }
}
