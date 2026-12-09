use std::error::Error;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;
use std::sync::Arc;

use mist_admission_controller::admitted_request::AdmittedRequest;
use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_kv_memory::kv_memory::KvMemory;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::admitted_decision::AdmittedDecision;
use crate::admitted_generation::AdmittedGeneration;
use crate::engine_step_events::EngineStepEvents;
use crate::inference_engine_error::InferenceEngineError;
use crate::pending_sequence::PendingSequence;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;

pub enum AdmittedSequence<TTokenConstraint> {
    Decision(AdmittedDecision),
    Generation(AdmittedGeneration<TTokenConstraint>),
}

impl<TTokenConstraint: TokenConstraint> AdmittedSequence<TTokenConstraint> {
    pub fn new(
        AdmittedRequest {
            request,
            sequence_memory,
        }: AdmittedRequest<PendingSequence<TTokenConstraint>>,
        vocabulary_token_ids: &Arc<AllowedTokenIdSet>,
    ) -> Self {
        match request {
            PendingSequence::Decision {
                decision_id,
                request,
                planned_fork,
            } => Self::Decision(AdmittedDecision::new(
                decision_id,
                request,
                sequence_memory,
                planned_fork,
            )),
            PendingSequence::Generation {
                generation_id,
                request,
            } => Self::Generation(AdmittedGeneration::new(
                generation_id,
                request,
                sequence_memory,
                Arc::clone(vocabulary_token_ids),
            )),
        }
    }

    pub fn advance<TBackendError: Error + 'static>(
        self,
        commit: SequenceStepCommit,
        readout_output: SequenceReadoutOutput,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        EngineStepEvents {
            completed_decision_rows,
            generation_events,
        }: &mut EngineStepEvents<TTokenConstraint::Error>,
    ) -> Result<SequenceAdvance<Self>, InferenceEngineError<TBackendError>> {
        match self {
            Self::Decision(decision_rows) => decision_rows
                .advance(
                    commit,
                    readout_output,
                    kv_memory,
                    tokens_per_kv_page,
                    completed_decision_rows,
                )
                .map(|sequence_advance| sequence_advance.continuing_as(Self::Decision)),
            Self::Generation(generation) => generation
                .advance(
                    commit,
                    readout_output,
                    kv_memory,
                    tokens_per_kv_page,
                    generation_events,
                )
                .map(|sequence_advance| sequence_advance.continuing_as(Self::Generation)),
        }
    }

    pub fn plan_step(
        &self,
        token_count: usize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, TryFromIntError> {
        match self {
            Self::Decision(decision_rows) => {
                decision_rows.plan_step(token_count, state_snapshot_interval_tokens, kv_memory)
            }
            Self::Generation(generation) => {
                generation.plan_step(token_count, state_snapshot_interval_tokens, kv_memory)
            }
        }
    }

    pub const fn token_counts(&self) -> SequenceTokenCounts {
        match self {
            Self::Decision(decision_rows) => decision_rows.token_counts(),
            Self::Generation(generation) => generation.token_counts(),
        }
    }
}
