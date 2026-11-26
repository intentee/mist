use std::cmp::Ordering;
use std::error::Error;
use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_generation_gateway::token_sampling::TokenSampling;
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
    /// Returns [`OpenAiApiError::SamplingParameterWithGreedyDecoding`] for a sampling parameter given with a zero temperature, or [`OpenAiApiError::SamplingParameterMissing`] for one missing with a positive temperature.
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
            [
                top_p.and(Some(SamplingParameter::TopP)),
                top_k.and(Some(SamplingParameter::TopK)),
                seed.and(Some(SamplingParameter::Seed)),
            ]
            .into_iter()
            .flatten()
            .next()
            .map_or(Ok(TokenSampling::Greedy), |parameter| {
                Err(OpenAiApiError::SamplingParameterWithGreedyDecoding { parameter })
            })
        } else {
            top_p
                .ok_or(OpenAiApiError::SamplingParameterMissing {
                    parameter: SamplingParameter::TopP,
                })
                .and_then(|top_p| {
                    top_k
                        .ok_or(OpenAiApiError::SamplingParameterMissing {
                            parameter: SamplingParameter::TopK,
                        })
                        .and_then(|top_k| {
                            seed.ok_or(OpenAiApiError::SamplingParameterMissing {
                                parameter: SamplingParameter::Seed,
                            })
                            .map(|seed| TokenSampling::TopKTopP {
                                parameters: TopKTopPParameters {
                                    temperature,
                                    top_k,
                                    top_p,
                                    seed,
                                },
                            })
                        })
                })
        }
    }
}
