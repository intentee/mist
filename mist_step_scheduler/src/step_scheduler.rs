use std::num::NonZeroU64;
use std::num::NonZeroUsize;

use crate::decode_token_allocation::DecodeTokenAllocation;
use crate::sequence_token_counts::SequenceTokenCounts;
use crate::step_scheduler_error::StepSchedulerError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepScheduler {
    step_token_budget: NonZeroUsize,
    tokens_per_kv_page: NonZeroUsize,
}

impl StepScheduler {
    /// # Errors
    ///
    /// Returns [`StepSchedulerError::StepTokenBudgetBelowTokensPerKvPage`] when a page-aligned prefill could never fit in a step, or [`StepSchedulerError::StepTokenBudgetExceedsUsize`] when the budget exceeds memory-sized integers.
    pub fn new(
        step_token_budget: NonZeroU64,
        tokens_per_kv_page: NonZeroUsize,
    ) -> Result<Self, StepSchedulerError> {
        NonZeroUsize::try_from(step_token_budget)
            .map_err(StepSchedulerError::StepTokenBudgetExceedsUsize)
            .and_then(|step_token_budget| {
                (step_token_budget >= tokens_per_kv_page)
                    .then_some(Self {
                        step_token_budget,
                        tokens_per_kv_page,
                    })
                    .ok_or(StepSchedulerError::StepTokenBudgetBelowTokensPerKvPage {
                        step_token_budget,
                        tokens_per_kv_page,
                    })
            })
    }

    #[must_use]
    pub fn token_counts_to_compute(
        &self,
        sequences_in_arrival_order: &[SequenceTokenCounts],
    ) -> Vec<usize> {
        let mut unscheduled_budget = self.step_token_budget.get();
        let mut allocate = |sequence: &SequenceTokenCounts| {
            let token_count =
                sequence.schedulable_token_count(unscheduled_budget, self.tokens_per_kv_page);

            unscheduled_budget = unscheduled_budget.saturating_sub(token_count);

            token_count
        };
        let decode_token_allocations: Vec<DecodeTokenAllocation> = sequences_in_arrival_order
            .iter()
            .map(|sequence| {
                if sequence.is_decoding() {
                    DecodeTokenAllocation::Decoding {
                        token_count: allocate(sequence),
                    }
                } else {
                    DecodeTokenAllocation::Prefilling
                }
            })
            .collect();

        sequences_in_arrival_order
            .iter()
            .zip(decode_token_allocations)
            .map(
                |(sequence, decode_token_allocation)| match decode_token_allocation {
                    DecodeTokenAllocation::Decoding { token_count } => token_count,
                    DecodeTokenAllocation::Prefilling => allocate(sequence),
                },
            )
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::num::NonZeroUsize;

    use super::StepScheduler;
    use crate::sequence_token_counts::SequenceTokenCounts;
    use crate::step_scheduler_error::StepSchedulerError;

    fn scheduler(tokens_per_kv_page: usize, step_token_budget: u64) -> StepScheduler {
        StepScheduler::new(
            NonZeroU64::new(step_token_budget).unwrap(),
            NonZeroUsize::new(tokens_per_kv_page).unwrap(),
        )
        .unwrap()
    }

    const fn prefilling(prompt: usize, cached: usize) -> SequenceTokenCounts {
        SequenceTokenCounts {
            prompt,
            known: prompt,
            cached,
        }
    }

    const fn decoding() -> SequenceTokenCounts {
        SequenceTokenCounts {
            prompt: 2,
            known: 3,
            cached: 2,
        }
    }

    #[test]
    fn decode_rows_take_the_budget_before_prefill_rows() {
        assert_eq!(
            scheduler(2, 4).token_counts_to_compute(&[prefilling(3, 0), decoding(), decoding()]),
            [2, 1, 1]
        );
    }

    #[test]
    fn prefill_beyond_the_budget_ends_at_the_last_page_boundary_within_it() {
        assert_eq!(
            scheduler(4, 10).token_counts_to_compute(&[prefilling(20, 0)]),
            [8]
        );
    }

    #[test]
    fn prefill_that_cannot_reach_a_page_boundary_leaves_the_budget_to_later_sequences() {
        assert_eq!(
            scheduler(4, 6).token_counts_to_compute(&[
                decoding(),
                decoding(),
                decoding(),
                prefilling(20, 4),
                prefilling(2, 0),
            ]),
            [1, 1, 1, 0, 2]
        );
    }

    #[test]
    fn step_token_budget_below_one_kv_page_is_rejected() {
        assert!(matches!(
            StepScheduler::new(NonZeroU64::new(3).unwrap(), NonZeroUsize::new(4).unwrap()),
            Err(StepSchedulerError::StepTokenBudgetBelowTokensPerKvPage { .. })
        ));
    }
}
