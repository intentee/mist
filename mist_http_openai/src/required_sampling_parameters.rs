use std::num::NonZeroU32;

use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

use crate::constants::QWEN4_NON_THINKING_TEMPERATURE;
use crate::constants::QWEN4_NON_THINKING_TOP_K;
use crate::constants::QWEN4_NON_THINKING_TOP_P;
use crate::constants::QWEN4_THINKING_TEMPERATURE;
use crate::constants::QWEN4_THINKING_TOP_K;
use crate::constants::QWEN4_THINKING_TOP_P;
use crate::constants::SAMPLING_PARAMETER_FLOAT_TOLERANCE;

/// Validated, locked stochastic sampling parameters required for a chat mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequiredSamplingParameters {
    temperature: f64,
    top_p: f64,
    top_k: NonZeroU32,
}

impl RequiredSamplingParameters {
    /// Official Qwen4-35B-A3B non-thinking sampling parameters (`temperature = 0.7`, `top_p = 0.80`, `top_k = 20`).
    #[must_use]
    pub const fn qwen4_non_thinking() -> Self {
        Self {
            temperature: QWEN4_NON_THINKING_TEMPERATURE,
            top_p: QWEN4_NON_THINKING_TOP_P,
            top_k: NonZeroU32::MIN.saturating_add(QWEN4_NON_THINKING_TOP_K.saturating_sub(1)),
        }
    }

    /// Official Qwen4-35B-A3B thinking sampling parameters (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`).
    #[must_use]
    pub const fn qwen4_thinking() -> Self {
        Self {
            temperature: QWEN4_THINKING_TEMPERATURE,
            top_p: QWEN4_THINKING_TOP_P,
            top_k: NonZeroU32::MIN.saturating_add(QWEN4_THINKING_TOP_K.saturating_sub(1)),
        }
    }

    /// Returns whether `requested` matches the required temperature within decimal tolerance (fail-closed).
    #[must_use]
    pub fn matches_temperature(&self, requested: f64) -> bool {
        requested.is_finite()
            && self.temperature.is_finite()
            && (requested - self.temperature).abs() <= SAMPLING_PARAMETER_FLOAT_TOLERANCE
    }

    /// Returns whether `requested` matches the required top-k exactly.
    #[must_use]
    pub const fn matches_top_k(&self, requested: NonZeroU32) -> bool {
        requested.get() == self.top_k.get()
    }

    /// Returns whether `requested` matches the required top-p within decimal tolerance (fail-closed).
    #[must_use]
    pub fn matches_top_p(&self, requested: f64) -> bool {
        requested.is_finite()
            && self.top_p.is_finite()
            && (requested - self.top_p).abs() <= SAMPLING_PARAMETER_FLOAT_TOLERANCE
    }

    /// Returns the required sampling temperature.
    #[must_use]
    pub const fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Builds the engine `TokenSampling` for these parameters with the provided `seed`.
    #[must_use]
    pub const fn token_sampling(&self, seed: u64) -> TokenSampling {
        TokenSampling::TopKTopP {
            parameters: TopKTopPParameters {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                seed,
            },
        }
    }

    /// Returns the required top-k cutoff.
    #[must_use]
    pub const fn top_k(&self) -> NonZeroU32 {
        self.top_k
    }

    /// Returns the required top-p cutoff.
    #[must_use]
    pub const fn top_p(&self) -> f64 {
        self.top_p
    }
}
