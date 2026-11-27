use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_backend::backend_step::BackendStep;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_state_slot_regions::CudaStateSlotRegions;
use crate::host_step_capacity::HostStepCapacity;
use crate::planned_sequence::PlannedSequence;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepPlan<'step> {
    pub sequences: Vec<PlannedSequence<'step>>,
}

impl<'step> StepPlan<'step> {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a step past the backend's token budget or batch rows, of a state slot scheduled twice, or of a sequence the backend cannot serve.
    pub fn new(
        BackendStep { sequences }: &'step BackendStep,
        &HostStepCapacity {
            token_budget,
            batch_row_capacity,
            max_kv_pages_per_sequence,
        }: &HostStepCapacity,
        cache_capacity: CudaCacheCapacity,
        state_slot_regions: &'step CudaStateSlotRegions,
        resident_kv_page_table_lengths: &'step BTreeMap<u32, usize>,
    ) -> Result<Self, CudaBackendError> {
        let token_count = sequences
            .iter()
            .map(|ScheduledSequence { new_token_ids, .. }| new_token_ids.len())
            .sum::<usize>();

        (sequences.len() <= batch_row_capacity.get())
            .then_some(())
            .ok_or(CudaBackendError::StepSequencesPastBatchRows {
                sequence_count: sequences.len(),
                batch_row_capacity,
            })
            .and_then(|()| {
                (token_count <= token_budget).then_some(()).ok_or(
                    CudaBackendError::StepTokensPastBudget {
                        token_count,
                        token_budget,
                    },
                )
            })
            .and_then(|()| {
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
                    .map(|scheduled| {
                        PlannedSequence::new(
                            scheduled,
                            cache_capacity,
                            max_kv_pages_per_sequence,
                            state_slot_regions,
                            resident_kv_page_table_lengths,
                        )
                    })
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
