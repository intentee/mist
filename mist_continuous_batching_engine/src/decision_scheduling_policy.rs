use std::num::NonZeroUsize;

use mist_step_scheduler::decision_prefill_deferral_policy::DecisionPrefillDeferralPolicy;

/// Scheduler and admission controls isolating completion decode from decision prefills.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DecisionSchedulingPolicy {
    pub prefill_deferral_policy: DecisionPrefillDeferralPolicy,
    pub max_mixed_load_decision_slots: Option<NonZeroUsize>,
}
