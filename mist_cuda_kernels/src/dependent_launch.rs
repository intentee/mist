use std::ffi::c_uint;
use std::num::NonZeroU32;

/// The most tokens of a round whose norm, `SwiGLU` and FP8 token quantization kernels let the next projection launch right after their dependency sync: with unconditional triggers, one and eight requests (decode rounds of at most 8 tokens) gained 0.7–2.7% on the 0.8B, 35B and 27B, sixteen and twenty-four requests were within 0.3% on the 27B, and thirty-two requests lost on all three (TODO.md, "Dependents launched early in small rounds").
const EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS: u32 = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DependentLaunch {
    AfterDependencySync,
    AtCompletion,
}

impl DependentLaunch {
    #[must_use]
    pub(crate) const fn of_round_tokens(round_tokens: NonZeroU32) -> Self {
        if round_tokens.get() <= EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS {
            Self::AfterDependencySync
        } else {
            Self::AtCompletion
        }
    }

    #[must_use]
    pub(crate) const fn kernel_parameter(self) -> c_uint {
        match self {
            Self::AfterDependencySync => 1,
            Self::AtCompletion => 0,
        }
    }
}
