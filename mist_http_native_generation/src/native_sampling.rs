use std::num::NonZeroU32;

use serde::Deserialize;

use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum NativeSampling {
    Greedy,
    TopKTopP {
        temperature: f64,
        top_k: NonZeroU32,
        top_p: f64,
        seed: u64,
    },
}

impl From<NativeSampling> for TokenSampling {
    fn from(native_sampling: NativeSampling) -> Self {
        match native_sampling {
            NativeSampling::Greedy => Self::Greedy,
            NativeSampling::TopKTopP {
                temperature,
                top_k,
                top_p,
                seed,
            } => Self::TopKTopP {
                parameters: TopKTopPParameters {
                    temperature,
                    top_k,
                    top_p,
                    seed,
                },
            },
        }
    }
}
