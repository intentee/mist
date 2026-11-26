use std::num::NonZeroUsize;
use std::num::TryFromIntError;
use std::sync::Arc;

use mist_admission_controller::admitted_request::AdmittedRequest;
use mist_backend::sequence_readout_vectors::SequenceReadoutVectors;
use mist_kv_memory::kv_memory::KvMemory;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_token_constraint::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::admitted_decision::AdmittedDecision;
use crate::admitted_generation::AdmittedGeneration;
use crate::engine_event::EngineEvent;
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
        fork_kv_page_count: usize,
    ) -> Self {
        match request {
            PendingSequence::Decision {
                decision_id,
                request,
            } => Self::Decision(AdmittedDecision::new(
                decision_id,
                request,
                sequence_memory,
                fork_kv_page_count,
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

    pub fn advance(
        self,
        token_count: usize,
        commit: SequenceStepCommit,
        output_rows: SequenceReadoutVectors,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        events: &mut Vec<EngineEvent<TTokenConstraint::Error>>,
    ) -> SequenceAdvance<Self> {
        match self {
            Self::Decision(decision_rows) => decision_rows
                .advance(
                    token_count,
                    commit,
                    output_rows,
                    kv_memory,
                    tokens_per_kv_page,
                    events,
                )
                .continuing_as(Self::Decision),
            Self::Generation(generation) => generation
                .advance(
                    token_count,
                    commit,
                    output_rows,
                    kv_memory,
                    tokens_per_kv_page,
                    events,
                )
                .continuing_as(Self::Generation),
        }
    }

    pub const fn arrival_index(&self) -> u64 {
        match self {
            Self::Decision(AdmittedDecision { decision_id, .. }) => decision_id.arrival_index,
            Self::Generation(AdmittedGeneration { generation_id, .. }) => {
                generation_id.arrival_index
            }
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
