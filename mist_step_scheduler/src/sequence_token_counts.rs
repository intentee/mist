use std::num::NonZeroUsize;

use crate::sequence_scheduling_class::SequenceSchedulingClass;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceTokenCounts {
    pub prompt: usize,
    pub known: usize,
    pub cached: usize,
    pub scheduling_class: SequenceSchedulingClass,
}

impl SequenceTokenCounts {
    #[must_use]
    pub const fn is_decoding(&self) -> bool {
        self.cached >= self.prompt && self.known.saturating_sub(self.cached) <= 1
    }

    pub(crate) fn schedulable_token_count(
        &self,
        unscheduled_budget: usize,
        tokens_per_kv_page: NonZeroUsize,
    ) -> usize {
        let pending_token_count = self.known.saturating_sub(self.cached);

        if pending_token_count <= unscheduled_budget {
            return pending_token_count;
        }

        let reach = self.cached.saturating_add(unscheduled_budget);

        reach
            .saturating_sub(reach % tokens_per_kv_page)
            .saturating_sub(self.cached)
    }
}
