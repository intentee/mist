use std::ffi::c_uint;
use std::num::NonZeroU32;

/// Maximum round token count that triggers early Programmatic Dependent Launch (PDL) after dependency sync instead of waiting for kernel completion.
const EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS: u32 = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DependentLaunch {
    AfterDependencySync,
    AtCompletion,
}

impl DependentLaunch {
    #[must_use]
    pub const fn for_round_token_count(round_token_count: NonZeroU32) -> Self {
        if round_token_count.get() <= EARLY_DEPENDENT_LAUNCH_MAX_ROUND_TOKENS {
            Self::AfterDependencySync
        } else {
            Self::AtCompletion
        }
    }

    #[must_use]
    pub const fn kernel_parameter(self) -> c_uint {
        match self {
            Self::AfterDependencySync => 1,
            Self::AtCompletion => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::DependentLaunch;

    #[test]
    fn small_rounds_trigger_early_dependent_launch_and_large_rounds_wait_for_completion() {
        let small = DependentLaunch::for_round_token_count(NonZeroU32::MIN.saturating_add(7));
        let large = DependentLaunch::for_round_token_count(NonZeroU32::MIN.saturating_add(8));

        assert_eq!(small, DependentLaunch::AfterDependencySync);
        assert_eq!(small.kernel_parameter(), 1);
        assert_eq!(large, DependentLaunch::AtCompletion);
        assert_eq!(large.kernel_parameter(), 0);
    }
}
