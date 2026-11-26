use std::collections::BTreeSet;

use mist_backend::backend_step::BackendStep;
use mist_backend::scheduled_sequence::ScheduledSequence;

use crate::cuda_backend_error::CudaBackendError;
use crate::planned_sequence::PlannedSequence;
use crate::step_limits::StepLimits;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepPlan<'step> {
    pub sequences: Vec<PlannedSequence<'step>>,
}

impl<'step> StepPlan<'step> {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a step past the backend's token budget, batch rows or page table capacity, of a state slot scheduled twice, or of a sequence the backend cannot serve.
    pub fn new(
        BackendStep { sequences }: &'step BackendStep,
        limits: &StepLimits,
    ) -> Result<Self, CudaBackendError> {
        let token_count = sequences
            .iter()
            .map(|ScheduledSequence { new_token_ids, .. }| new_token_ids.len())
            .sum::<usize>();
        let page_table_entry_count = sequences
            .iter()
            .map(|ScheduledSequence { kv_page_table, .. }| kv_page_table.len())
            .sum::<usize>();

        usize::try_from(limits.batch_row_capacity)
            .ok()
            .filter(|&batch_row_capacity| sequences.len() <= batch_row_capacity)
            .ok_or(CudaBackendError::StepSequencesPastBatchRows {
                sequence_count: sequences.len(),
                batch_row_capacity: limits.batch_row_capacity,
            })
            .and_then(|_| {
                usize::try_from(limits.token_budget)
                    .ok()
                    .filter(|&token_budget| token_count <= token_budget)
                    .ok_or(CudaBackendError::StepTokensPastBudget {
                        token_count,
                        token_budget: limits.token_budget,
                    })
            })
            .and_then(|_| {
                usize::try_from(limits.page_table_entry_capacity)
                    .ok()
                    .filter(|&capacity| page_table_entry_count <= capacity)
                    .ok_or(CudaBackendError::StepPageTableEntriesPastCapacity {
                        page_table_entry_count,
                        page_table_entry_capacity: limits.page_table_entry_capacity,
                    })
            })
            .and_then(|_| {
                sequences.iter().try_fold(
                    BTreeSet::new(),
                    |mut scheduled_slots, &ScheduledSequence { state_slot, .. }| {
                        scheduled_slots
                            .insert(state_slot)
                            .then_some(scheduled_slots)
                            .ok_or(CudaBackendError::StateSlotScheduledTwice { state_slot })
                    },
                )
            })
            .and_then(|_| {
                sequences
                    .iter()
                    .map(|scheduled| PlannedSequence::new(scheduled, limits))
                    .collect::<Result<Vec<PlannedSequence<'step>>, CudaBackendError>>()
            })
            .map(|sequences| Self { sequences })
    }

    #[must_use]
    pub fn round_count(&self) -> usize {
        self.sequences
            .iter()
            .map(|PlannedSequence { segments, .. }| segments.len())
            .fold(0, usize::max)
    }
}
