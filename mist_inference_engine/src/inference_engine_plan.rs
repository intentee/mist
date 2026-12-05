use std::error::Error;
use std::num::NonZeroUsize;

use mist_backend::backend_profile::BackendProfile;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_step_scheduler::step_scheduler::StepScheduler;

use crate::inference_engine_error::InferenceEngineError;

#[derive(Clone, Debug)]
pub struct InferenceEnginePlan {
    pub capacity_plan: CapacityPlan,
    pub backend_profile: BackendProfile,
    pub(crate) unreserved_sequence_memory: SequenceMemoryReservations,
    pub(crate) step_scheduler: StepScheduler,
    pub(crate) tokens_per_kv_page: NonZeroUsize,
    pub(crate) state_snapshot_interval_tokens: NonZeroUsize,
    pub(crate) snapshot_kv_pages_per_fork: usize,
}

impl InferenceEnginePlan {
    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of a capacity plan or backend profile whose counts do not fit the engine's indices or whose step budget is below one KV page.
    pub fn new<TBackendError: Error + 'static>(
        capacity_plan: &CapacityPlan,
        backend_profile: &BackendProfile,
    ) -> Result<Self, InferenceEngineError<TBackendError>> {
        NonZeroUsize::try_from(backend_profile.tokens_per_kv_page)
            .map_err(InferenceEngineError::TokensPerKvPageExceedsUsize)
            .and_then(|tokens_per_kv_page| {
                NonZeroUsize::try_from(capacity_plan.state_snapshot_interval_in_kv_pages())
                    .map_err(InferenceEngineError::StateSnapshotIntervalExceedsUsize)
                    .and_then(|state_snapshot_interval_in_kv_pages| {
                        state_snapshot_interval_in_kv_pages
                            .checked_mul(tokens_per_kv_page)
                            .ok_or(InferenceEngineError::StateSnapshotIntervalOverflow)
                    })
                    .and_then(|state_snapshot_interval_tokens| {
                        usize::try_from(capacity_plan.kv_pages_per_recurrent_state)
                            .map_err(InferenceEngineError::KvPagesPerRecurrentStateExceedsUsize)
                            .and_then(|snapshot_kv_pages_per_fork| {
                                SequenceMemoryReservations::new(capacity_plan, backend_profile)
                                    .map_err(
                                        InferenceEngineError::SequenceMemoryReservationsNotCreatable,
                                    )
                                    .and_then(|unreserved_sequence_memory| {
                                        StepScheduler::new(
                                            backend_profile.step_token_budget,
                                            tokens_per_kv_page,
                                        )
                                        .map(|step_scheduler| Self {
                                            capacity_plan: *capacity_plan,
                                            backend_profile: *backend_profile,
                                            unreserved_sequence_memory,
                                            step_scheduler,
                                            tokens_per_kv_page,
                                            state_snapshot_interval_tokens,
                                            snapshot_kv_pages_per_fork,
                                        })
                                        .map_err(InferenceEngineError::StepSchedulerNotCreatable)
                                    })
                            })
                    })
            })
    }
}
