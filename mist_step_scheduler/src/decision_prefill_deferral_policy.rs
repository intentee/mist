use crate::constants::DEFAULT_COMPLETION_DECODE_WINDOW_STEPS;

/// Policy reserving consecutive pure-decode steps for completions before coalescing decision prefills.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecisionPrefillDeferralPolicy {
    pub completion_decode_window_steps: usize,
}

impl Default for DecisionPrefillDeferralPolicy {
    fn default() -> Self {
        Self {
            completion_decode_window_steps: DEFAULT_COMPLETION_DECODE_WINDOW_STEPS,
        }
    }
}
