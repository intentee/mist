use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_admission_controller::admitted_request::AdmittedRequest;
use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_kv_memory::kv_memory::KvMemory;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::admitted_generation::AdmittedGeneration;
use crate::engine_step_events::EngineStepEvents;
use crate::generation_id::GenerationId;
use crate::inference_engine_error::InferenceEngineError;
use crate::pending_sequence::PendingSequence;
use crate::preempted_sequence::PreemptedSequence;
use crate::releasable_sequence_memory::ReleasableSequenceMemory;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;

pub struct AdmittedSequence<TTokenConstraint: TokenConstraint> {
    generation: AdmittedGeneration<TTokenConstraint>,
}

impl<TTokenConstraint: TokenConstraint> AdmittedSequence<TTokenConstraint> {
    pub fn new(
        AdmittedRequest {
            request,
            sequence_memory,
        }: AdmittedRequest<PendingSequence<TTokenConstraint>>,
        vocabulary_token_ids: &Arc<AllowedTokenIdSet>,
    ) -> Self {
        Self {
            generation: match request {
                PendingSequence::Fresh {
                    generation_id,
                    request,
                } => AdmittedGeneration::new(
                    generation_id,
                    request,
                    sequence_memory,
                    Arc::clone(vocabulary_token_ids),
                ),
                PendingSequence::Preempted(preempted_generation) => {
                    AdmittedGeneration::from_preempted(preempted_generation, sequence_memory)
                }
            },
        }
    }

    pub fn advance<TBackendError: Error + 'static>(
        self,
        commit: SequenceStepCommit,
        readout_output: SequenceReadoutOutput,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        EngineStepEvents { generation_events }: &mut EngineStepEvents<TTokenConstraint::Error>,
        released_duplicate_kv_pages: &mut bool,
    ) -> Result<SequenceAdvance<Self>, InferenceEngineError<TBackendError>> {
        self.generation
            .advance(
                commit,
                readout_output,
                kv_memory,
                tokens_per_kv_page,
                generation_events,
                released_duplicate_kv_pages,
            )
            .map(|sequence_advance| {
                sequence_advance.continuing_as(|generation| Self { generation })
            })
    }

    pub const fn allocated_kv_page_count(&self) -> usize {
        self.generation.allocated_kv_page_count()
    }

    pub fn append_kv_page(&mut self, kv_page: u32) {
        self.generation.append_kv_page(kv_page);
    }

    pub const fn generation_id(&self) -> GenerationId {
        self.generation.generation_id
    }

    pub fn into_preempted(self) -> PreemptedSequence<TTokenConstraint> {
        self.generation.into_preempted()
    }

    pub fn into_releasable_sequence_memory(self) -> ReleasableSequenceMemory {
        self.generation.into_releasable_sequence_memory()
    }

    pub fn plan_step<TBackendError: Error + 'static>(
        &mut self,
        token_count: usize,
        tokens_per_kv_page: NonZeroUsize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, InferenceEngineError<TBackendError>> {
        self.generation.plan_step(
            token_count,
            tokens_per_kv_page,
            state_snapshot_interval_tokens,
            kv_memory,
        )
    }

    pub const fn required_kv_page_count_after(
        &self,
        token_count: usize,
        tokens_per_kv_page: NonZeroUsize,
    ) -> usize {
        self.generation
            .required_kv_page_count_after(token_count, tokens_per_kv_page)
    }

    pub const fn token_counts(&self) -> SequenceTokenCounts {
        self.generation.token_counts()
    }
}
