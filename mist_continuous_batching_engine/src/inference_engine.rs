use std::iter;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_admission_controller::admission_controller::AdmissionController;
use mist_admission_controller::admission_workload_class::AdmissionWorkloadClass;
use mist_admission_controller::submission_outcome::SubmissionOutcome;
use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::mtp_draft_chain_output::MtpDraftChainOutput;
use mist_backend::mtp_draft_chain_sequence::MtpDraftChainSequence;
use mist_backend::mtp_draft_sequence::MtpDraftSequence;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::sequence_readout_shape::SequenceReadoutShape;
use mist_backend::speculative_verification_commit::SpeculativeVerificationCommit;
use mist_kv_memory::kv_memory::KvMemory;
use mist_speculative_verification::speculative_verifier::SpeculativeVerifier;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_step_scheduler::step_scheduler::StepScheduler;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;

use crate::admission_demand::AdmissionDemand;
use crate::admitted_sequence::AdmittedSequence;
use crate::engine_occupancy::EngineOccupancy;
use crate::engine_step_events::EngineStepEvents;
use crate::generation_id::GenerationId;
use crate::generation_request::GenerationRequest;
use crate::inference_engine_error::InferenceEngineError;
use crate::inference_engine_plan::InferenceEnginePlan;
use crate::log_probability_request::LogProbabilityRequest;
use crate::output_constraint::OutputConstraint;
use crate::pending_engine_step::PendingEngineStep;
use crate::pending_sequence::PendingSequence;
use crate::planned_state_snapshot::PlannedStateSnapshot;
use crate::preempted_sequence::PreemptedSequence;
use crate::releasable_sequence_memory::ReleasableSequenceMemory;
use crate::resolved_speculative_outcome::ResolvedSpeculativeOutcome;
use crate::resolved_step_outputs::ResolvedStepOutputs;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_draft_state::SequenceDraftState;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_output::SequenceStepOutput;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::speculative_verify_plan::SpeculativeVerifyPlan;
use crate::step_participation::StepParticipation;

type EngineError<TBackend> = InferenceEngineError<<TBackend as Backend>::Error>;

struct FinishedSequence {
    memory: ReleasableSequenceMemory,
    workload_class: AdmissionWorkloadClass,
}

pub struct InferenceEngine<TBackend: Backend, TTokenConstraint: TokenConstraint> {
    backend: TBackend,
    admission_controller: AdmissionController<PendingSequence<TTokenConstraint>>,
    step_scheduler: StepScheduler,
    tokens_per_kv_page: NonZeroUsize,
    state_snapshot_interval_tokens: NonZeroUsize,
    step_token_budget: usize,
    max_context_tokens: usize,
    admitted_sequences: Vec<AdmittedSequence<TTokenConstraint>>,
    next_arrival_index: u64,
    pure_decode_streak: usize,
}

impl<TBackend: Backend<Error: 'static>, TTokenConstraint: TokenConstraint>
    InferenceEngine<TBackend, TTokenConstraint>
{
    /// # Errors
    ///
    /// Returns [`InferenceEngineError::BackendProfileDiffersFromPlan`] when the backend reports another profile than the one the engine was planned for.
    pub fn new(
        backend: TBackend,
        InferenceEnginePlan {
            capacity_plan,
            backend_profile: planned_backend_profile,
            unreserved_sequence_memory,
            step_scheduler,
            max_mixed_load_decision_slots,
            tokens_per_kv_page,
            state_snapshot_interval_tokens,
        }: &InferenceEnginePlan,
    ) -> Result<Self, InferenceEngineError<TBackend::Error>> {
        let backend_profile = backend.profile();

        if backend_profile != *planned_backend_profile {
            return Err(InferenceEngineError::BackendProfileDiffersFromPlan {
                backend_profile: Box::new(backend_profile),
                planned_backend_profile: Box::new(*planned_backend_profile),
            });
        }

        Ok(Self {
            backend,
            admission_controller: AdmissionController::new(
                unreserved_sequence_memory.clone(),
                capacity_plan,
                *tokens_per_kv_page,
                *max_mixed_load_decision_slots,
            ),
            step_scheduler: *step_scheduler,
            tokens_per_kv_page: *tokens_per_kv_page,
            state_snapshot_interval_tokens: *state_snapshot_interval_tokens,
            step_token_budget: usize::try_from(backend_profile.step_token_budget.get())
                .unwrap_or(usize::MAX),
            max_context_tokens: usize::try_from(capacity_plan.served_context_tokens)
                .unwrap_or(usize::MAX),
            admitted_sequences: Vec::new(),
            next_arrival_index: 0,
            pure_decode_streak: 0,
        })
    }

    /// Plans and asynchronously enqueues the next inference step on the backend.
    ///
    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of scheduling, page allocation, or backend enqueueing.
    pub fn begin_step(
        &mut self,
    ) -> Result<PendingEngineStep<TBackend::PendingStep>, InferenceEngineError<TBackend::Error>>
    {
        self.schedule_and_ensure_kv_pages()
            .and_then(|token_counts| {
                let is_pure_completion_decode =
                    Self::is_pure_completion_decode_step(&self.admitted_sequences, &token_counts);
                let mut scheduled_commits = Vec::new();
                let mut in_progress_snapshots = Vec::new();

                match self.plan_and_enqueue_step(
                    token_counts,
                    &mut scheduled_commits,
                    &mut in_progress_snapshots,
                ) {
                    Ok(pending_step) => {
                        self.pure_decode_streak = if is_pure_completion_decode {
                            self.pure_decode_streak.saturating_add(1)
                        } else {
                            0
                        };
                        Ok(pending_step)
                    }
                    Err(error) => {
                        Self::release_uncommitted_state_snapshots(
                            &mut self.admission_controller.kv_memory,
                            scheduled_commits
                                .into_iter()
                                .map(
                                    |StepParticipation {
                                         commit:
                                             SequenceStepCommit {
                                                 planned_state_snapshots,
                                                 ..
                                             },
                                         ..
                                     }| planned_state_snapshots,
                                )
                                .chain(iter::once(in_progress_snapshots)),
                        );

                        Err(error)
                    }
                }
            })
    }

    /// # Errors
    ///
    /// Returns [`InferenceEngineError::SequenceReleaseFailed`] when admission control cannot release the cancelled sequence or admit queued requests unblocked by cancellation.
    pub fn cancel_generation(
        &mut self,
        generation_id: GenerationId,
    ) -> Result<(), InferenceEngineError<TBackend::Error>> {
        let mut remaining = Vec::with_capacity(self.admitted_sequences.len());
        let mut cancelled = None;

        for sequence in mem::take(&mut self.admitted_sequences) {
            if cancelled.is_none() && sequence.generation_id() == generation_id {
                cancelled = Some(sequence);
            } else {
                remaining.push(sequence);
            }
        }

        self.admitted_sequences = remaining;

        if let Some(admitted_sequence) = cancelled {
            let workload_class = admitted_sequence.workload_class();
            let ReleasableSequenceMemory {
                private_reservation,
                referenced_node_path,
                retained_resume_snapshot_node,
            } = admitted_sequence.into_releasable_sequence_memory();

            self.admission_controller.finish_sequence(
                private_reservation,
                &referenced_node_path,
                retained_resume_snapshot_node,
                workload_class,
            )
        } else {
            self.admission_controller
                .cancel_queued_request(|pending_sequence| {
                    pending_sequence.generation_id() == generation_id
                })
        }
        .map_err(InferenceEngineError::SequenceReleaseFailed)
        .map(|newly_admitted| {
            self.admitted_sequences
                .extend(newly_admitted.into_iter().map(|admitted_request| {
                    AdmittedSequence::new(admitted_request, self.backend.vocabulary_token_ids())
                }));
        })
    }

    /// Completes an in-flight step returned by [`Self::begin_step`] and advances sequence state.
    ///
    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of backend completion, readout mismatch, or sequence advancement.
    pub fn finish_step(
        &mut self,
        PendingEngineStep {
            pending_backend_step,
            scheduled_commits,
            requested_readout_shapes,
            is_deferred_verify_step,
        }: PendingEngineStep<TBackend::PendingStep>,
    ) -> Result<EngineStepEvents<TTokenConstraint::Error>, InferenceEngineError<TBackend::Error>>
    {
        let scheduled_sequence_count = scheduled_commits.len();
        let completed = self
            .backend
            .complete_step(pending_backend_step)
            .map_err(InferenceEngineError::BackendStepFailed)
            .and_then(
                |BackendStepOutput {
                     sequences: readout_outputs,
                 }| {
                    let output_sequence_count = readout_outputs.len();

                    (output_sequence_count == scheduled_sequence_count)
                        .then_some(readout_outputs)
                        .ok_or(InferenceEngineError::BackendOutputCountMismatch {
                            scheduled_sequence_count,
                            output_sequence_count,
                        })
                },
            )
            .and_then(|readout_outputs| {
                let returned_readout_shapes: Vec<SequenceReadoutShape> = readout_outputs
                    .iter()
                    .map(SequenceReadoutOutput::shape)
                    .collect();

                (returned_readout_shapes == requested_readout_shapes)
                    .then_some(readout_outputs)
                    .ok_or(InferenceEngineError::BackendReadoutShapesMismatch {
                        requested_readout_shapes,
                        returned_readout_shapes,
                    })
            });

        match completed {
            Ok(readout_outputs) => {
                let ResolvedStepOutputs {
                    sequence_step_outputs,
                    verify_commits,
                } = Self::resolve_step_outputs(
                    scheduled_commits,
                    readout_outputs,
                    is_deferred_verify_step,
                );
                if is_deferred_verify_step
                    && let Err(error) = self
                        .backend
                        .commit_speculative_verification(&verify_commits)
                        .map_err(InferenceEngineError::BackendStepFailed)
                {
                    Self::release_uncommitted_state_snapshots(
                        &mut self.admission_controller.kv_memory,
                        sequence_step_outputs.into_iter().map(
                            |SequenceStepOutput {
                                 commit:
                                     SequenceStepCommit {
                                         planned_state_snapshots,
                                         ..
                                     },
                                 ..
                             }| planned_state_snapshots,
                        ),
                    );
                    return Err(error);
                }
                self.advance_sequences(sequence_step_outputs)
            }
            Err(error) => {
                Self::release_uncommitted_state_snapshots(
                    &mut self.admission_controller.kv_memory,
                    scheduled_commits.into_iter().map(
                        |StepParticipation {
                             commit:
                                 SequenceStepCommit {
                                     planned_state_snapshots,
                                     ..
                                 },
                             ..
                         }| planned_state_snapshots,
                    ),
                );

                Err(error)
            }
        }
    }

    #[must_use]
    pub fn has_work(&self) -> bool {
        !self.admitted_sequences.is_empty() || self.admission_controller.queued_request_count() > 0
    }

    #[must_use]
    pub fn into_backend(self) -> TBackend {
        self.backend
    }

    #[must_use]
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    #[must_use]
    pub fn occupancy(&self) -> EngineOccupancy {
        let queued_decision_requests = self.admission_controller.queued_decision_count();
        let queued_requests = self.admission_controller.queued_request_count();
        let admitted_completion_generations = self.admission_controller.admitted_completion_count();
        let admitted_decision_generations = self.admission_controller.admitted_decision_count();
        EngineOccupancy {
            kv_memory: self.admission_controller.kv_memory.occupancy(),
            queued_requests,
            queued_completion_requests: queued_requests.saturating_sub(queued_decision_requests),
            queued_decision_requests,
            admitted_generations: self.admitted_sequences.len(),
            admitted_completion_generations,
            admitted_decision_generations,
        }
    }

    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of the backend when the step cannot be run or returns other outputs than the step scheduled, of a sequence position the backend cannot address, of filled KV pages the KV memory cannot cache, or of a finished sequence or queued request admission control cannot release or reserve.
    pub fn step(
        &mut self,
    ) -> Result<EngineStepEvents<TTokenConstraint::Error>, InferenceEngineError<TBackend::Error>>
    {
        self.begin_step()
            .and_then(|pending_step| self.finish_step(pending_step))
    }

    /// # Errors
    ///
    /// Returns [`InferenceEngineError::AdmissionControllerFailedOnSubmission`] when admission control cannot reserve memory for the request, which leaves the engine inconsistent. Otherwise returns, inside it, the [`InferenceEngineError`] of a request without prompt tokens, with a prompt token outside the embedding or one the vocabulary assigns no token to, whose worst case cannot be counted, or that admission control rejects.
    pub fn submit_generation(
        &mut self,
        request: GenerationRequest<TTokenConstraint>,
    ) -> Result<Result<GenerationId, EngineError<TBackend>>, EngineError<TBackend>> {
        let generation_id = GenerationId {
            arrival_index: self.next_arrival_index,
        };

        match self.generation_admission_demand(&request) {
            Err(rejection) => Ok(Err(rejection)),
            Ok(admission_demand) => self
                .submit_for_admission(
                    PendingSequence::Fresh {
                        generation_id,
                        request,
                    },
                    admission_demand,
                )
                .map(|admission| admission.map(|()| generation_id)),
        }
    }

    fn admission_demand(
        worst_case_token_count: usize,
        initial_token_count: usize,
        private_snapshot_kv_page_count: usize,
    ) -> Result<AdmissionDemand, InferenceEngineError<TBackend::Error>> {
        u64::try_from(worst_case_token_count)
            .map_err(InferenceEngineError::WorstCaseTokenCountExceedsU64)
            .and_then(|worst_case_token_count| {
                u64::try_from(initial_token_count)
                    .map_err(InferenceEngineError::WorstCaseTokenCountExceedsU64)
                    .and_then(|initial_token_count| {
                        u64::try_from(private_snapshot_kv_page_count)
                            .map_err(InferenceEngineError::PrivateSnapshotKvPageCountExceedsU64)
                            .map(|private_snapshot_kv_pages| AdmissionDemand {
                                worst_case_tokens: worst_case_token_count,
                                initial_tokens: initial_token_count,
                                private_snapshot_kv_pages,
                            })
                    })
            })
    }

    fn advance_sequences(
        &mut self,
        sequence_step_outputs: Vec<SequenceStepOutput>,
    ) -> Result<EngineStepEvents<TTokenConstraint::Error>, InferenceEngineError<TBackend::Error>>
    {
        let mut events = EngineStepEvents {
            generation_events: Vec::new(),
        };
        let mut continuing_sequences = Vec::new();
        let mut finished_sequence_memories = Vec::new();
        let mut released_duplicate_kv_pages = false;
        let kv_memory = &mut self.admission_controller.kv_memory;
        let tokens_per_kv_page = self.tokens_per_kv_page;

        let mut scheduled_outputs = sequence_step_outputs.into_iter().peekable();

        mem::take(&mut self.admitted_sequences)
            .into_iter()
            .enumerate()
            .try_for_each(|(sequence_index, admitted_sequence)| {
                if let Some(step_output) = scheduled_outputs.next_if(
                    |SequenceStepOutput {
                         sequence_index: scheduled_index,
                         ..
                     }| *scheduled_index == sequence_index,
                ) {
                    let workload_class = admitted_sequence.workload_class();
                    admitted_sequence
                        .advance(
                            step_output,
                            kv_memory,
                            tokens_per_kv_page,
                            &mut events,
                            &mut released_duplicate_kv_pages,
                        )
                        .map(|sequence_advance| match sequence_advance {
                            SequenceAdvance::Continuing(admitted_sequence) => {
                                continuing_sequences.push(admitted_sequence);
                            }
                            SequenceAdvance::Ended(memory) => {
                                finished_sequence_memories.push(FinishedSequence {
                                    memory,
                                    workload_class,
                                });
                            }
                        })
                } else {
                    continuing_sequences.push(admitted_sequence);

                    Ok(())
                }
            })
            .and_then(|()| {
                self.admitted_sequences = continuing_sequences;
                let any_sequence_finished = !finished_sequence_memories.is_empty();

                finished_sequence_memories
                    .into_iter()
                    .try_for_each(
                        |FinishedSequence {
                             memory:
                                 ReleasableSequenceMemory {
                                     private_reservation,
                                     referenced_node_path,
                                     retained_resume_snapshot_node,
                                 },
                             workload_class,
                         }| {
                            self.admission_controller
                                .finish_sequence(
                                    private_reservation,
                                    &referenced_node_path,
                                    retained_resume_snapshot_node,
                                    workload_class,
                                )
                                .map_err(InferenceEngineError::SequenceReleaseFailed)
                                .map(|admitted_requests| {
                                    self.admitted_sequences.extend(
                                        admitted_requests.into_iter().map(|admitted_request| {
                                            AdmittedSequence::new(
                                                admitted_request,
                                                self.backend.vocabulary_token_ids(),
                                            )
                                        }),
                                    );
                                })
                        },
                    )
                    .and_then(|()| {
                        if released_duplicate_kv_pages && !any_sequence_finished {
                            self.admission_controller
                                .admit_queued_requests()
                                .map_err(InferenceEngineError::SequenceReleaseFailed)
                                .map(|admitted_requests| {
                                    self.admitted_sequences.extend(
                                        admitted_requests.into_iter().map(|admitted_request| {
                                            AdmittedSequence::new(
                                                admitted_request,
                                                self.backend.vocabulary_token_ids(),
                                            )
                                        }),
                                    );
                                })
                        } else {
                            Ok(())
                        }
                    })
            })
            .map(|()| events)
    }

    fn allocate_missing_kv_pages_for_sequence(
        admitted_sequence: &mut AdmittedSequence<TTokenConstraint>,
        required_kv_pages: usize,
        kv_memory: &mut KvMemory,
    ) -> Result<bool, InferenceEngineError<TBackend::Error>> {
        let mut allocated_all = true;
        let mut allocation = Ok(());

        while allocation.is_ok()
            && allocated_all
            && admitted_sequence.allocated_kv_page_count() < required_kv_pages
        {
            allocation = kv_memory
                .try_reserve_kv_page()
                .map_err(InferenceEngineError::KvMemoryOperationFailed)
                .map(|allocated_page| {
                    if let Some(kv_page) = allocated_page {
                        admitted_sequence.append_kv_page(kv_page);
                    } else {
                        allocated_all = false;
                    }
                });
        }

        allocation.map(|()| allocated_all)
    }

    fn ensure_token_ids_in_vocabulary<'token>(
        &self,
        token_ids: impl IntoIterator<Item = &'token u32>,
    ) -> Result<(), InferenceEngineError<TBackend::Error>> {
        let embedding_row_count = self.backend.embedding_row_count();

        token_ids.into_iter().try_for_each(|&token_id| {
            if token_id >= embedding_row_count {
                Err(InferenceEngineError::PromptTokenIdOutsideEmbedding {
                    token_id,
                    embedding_row_count,
                })
            } else if self.backend.vocabulary_token_ids().contains(token_id) {
                Ok(())
            } else {
                Err(InferenceEngineError::PromptTokenIdUnassigned { token_id })
            }
        })
    }

    fn generation_admission_demand(
        &self,
        GenerationRequest {
            prompt_token_ids,
            max_generated_token_count,
            log_probability_request,
            ..
        }: &GenerationRequest<TTokenConstraint>,
    ) -> Result<AdmissionDemand, InferenceEngineError<TBackend::Error>> {
        let prompt_token_count = prompt_token_ids.len();
        let max_generated_token_count = *max_generated_token_count;

        if prompt_token_count == 0 {
            return Err(InferenceEngineError::EmptyPrompt);
        }

        self.ensure_token_ids_in_vocabulary(prompt_token_ids)?;

        if let LogProbabilityRequest::SelectedLogits { token_ids } = log_probability_request {
            if token_ids.is_empty() {
                return Err(InferenceEngineError::EmptySelectedLogitTokenIds);
            }
            let max_count = self.backend.max_selected_logit_columns();
            if token_ids.len() > max_count {
                return Err(
                    InferenceEngineError::SelectedLogitTokenCountExceedsBackendLimit {
                        requested_count: token_ids.len(),
                        max_count,
                    },
                );
            }
            self.ensure_token_ids_in_vocabulary(token_ids.iter())?;
        }

        prompt_token_count
            .checked_add(max_generated_token_count.get())
            .ok_or(InferenceEngineError::WorstCaseTokenCountOverflow {
                prompt_token_count,
                max_generated_token_count,
            })
            .and_then(|worst_case_token_count| {
                Self::admission_demand(worst_case_token_count, prompt_token_count, 0)
            })
    }

    fn is_pure_completion_decode_step(
        admitted_sequences: &[AdmittedSequence<TTokenConstraint>],
        token_counts: &[usize],
    ) -> bool {
        let mut has_decoding_completion = false;
        for (sequence, &count) in admitted_sequences.iter().zip(token_counts) {
            if count == 0 {
                continue;
            }
            if !sequence.token_counts().is_decoding() {
                return false;
            }
            has_decoding_completion |= !sequence.is_decision();
        }
        has_decoding_completion
    }

    fn plan_and_enqueue_step(
        &mut self,
        token_counts: Vec<usize>,
        scheduled_commits: &mut Vec<StepParticipation>,
        in_progress_snapshots: &mut Vec<PlannedStateSnapshot>,
    ) -> Result<PendingEngineStep<TBackend::PendingStep>, InferenceEngineError<TBackend::Error>>
    {
        let draft_plans = self.run_speculative_drafting(&token_counts)?;
        let tokens_per_kv_page = self.tokens_per_kv_page;
        let state_snapshot_interval_tokens = self.state_snapshot_interval_tokens;
        let kv_memory = &mut self.admission_controller.kv_memory;
        let mut sequences = Vec::new();

        self.admitted_sequences
            .iter_mut()
            .zip(token_counts)
            .zip(draft_plans)
            .enumerate()
            .try_for_each(
                |(sequence_index, ((admitted_sequence, token_count), draft_plan))| {
                    if token_count == 0 {
                        Ok(())
                    } else {
                        let planned = match draft_plan {
                            Some(SpeculativeVerifyPlan {
                                draft_token_ids,
                                verify_rows,
                            }) => admitted_sequence
                                .plan_speculative_verify_step(draft_token_ids, verify_rows),
                            None => admitted_sequence.plan_step(
                                token_count,
                                tokens_per_kv_page,
                                state_snapshot_interval_tokens,
                                kv_memory,
                                in_progress_snapshots,
                            ),
                        };
                        planned.map(
                            |SequenceStepPlan {
                                 scheduled_sequence,
                                 commit,
                             }| {
                                sequences.push(scheduled_sequence);
                                scheduled_commits.push(StepParticipation {
                                    sequence_index,
                                    commit,
                                });
                            },
                        )
                    }
                },
            )
            .and_then(|()| {
                let backend_step = BackendStep { sequences };
                let is_deferred_verify_step = backend_step.has_speculative_verify();
                let requested_readout_shapes: Vec<SequenceReadoutShape> = backend_step
                    .sequences
                    .iter()
                    .map(
                        |ScheduledSequence {
                             readout,
                             new_token_ids,
                             ..
                         }| { readout.output_shape(new_token_ids.len()) },
                    )
                    .collect();

                self.backend
                    .enqueue_step(&backend_step)
                    .map_err(InferenceEngineError::BackendStepFailed)
                    .map(|pending_backend_step| PendingEngineStep {
                        pending_backend_step,
                        scheduled_commits: mem::take(scheduled_commits),
                        requested_readout_shapes,
                        is_deferred_verify_step,
                    })
            })
    }

    fn preallocate_speculative_kv_pages(
        &mut self,
        token_counts: &[usize],
    ) -> Result<(), InferenceEngineError<TBackend::Error>> {
        let max_draft = self.backend.max_speculative_draft_tokens() as usize;
        if max_draft == 0 {
            return Ok(());
        }
        let kv_memory = &mut self.admission_controller.kv_memory;
        let tokens_per_kv_page = self.tokens_per_kv_page;
        let mut allocation = Ok(());
        let mut has_free_pages = true;
        let mut sequences = self.admitted_sequences.iter_mut().zip(token_counts);
        while allocation.is_ok()
            && has_free_pages
            && let Some((admitted_sequence, &token_count)) = sequences.next()
        {
            if token_count == 1 && admitted_sequence.has_pending_mtp_confirmed_tokens() {
                let desired_draft =
                    max_draft.min(admitted_sequence.remaining_speculative_draft_capacity());
                if desired_draft > 0 {
                    let target_pages = admitted_sequence.required_kv_page_count_after(
                        token_count.saturating_add(desired_draft),
                        tokens_per_kv_page,
                    );
                    allocation = Self::allocate_missing_kv_pages_for_sequence(
                        admitted_sequence,
                        target_pages,
                        kv_memory,
                    )
                    .map(|allocated_all| has_free_pages = allocated_all);
                }
            }
        }
        allocation
    }

    fn release_uncommitted_state_snapshots(
        kv_memory: &mut KvMemory,
        snapshot_batches: impl IntoIterator<Item = Vec<PlannedStateSnapshot>>,
    ) {
        for planned_state_snapshots in snapshot_batches {
            for PlannedStateSnapshot { snapshot_pages, .. } in planned_state_snapshots {
                kv_memory.return_uncommitted_snapshot_storage(snapshot_pages);
            }
        }
    }

    fn resolve_step_outputs(
        scheduled_commits: Vec<StepParticipation>,
        readout_outputs: Vec<SequenceReadoutOutput>,
        is_deferred_verify_step: bool,
    ) -> ResolvedStepOutputs {
        let mut verify_commits = Vec::new();
        let sequence_step_outputs = scheduled_commits
            .into_iter()
            .zip(readout_outputs)
            .map(
                |(
                    StepParticipation {
                        sequence_index,
                        commit,
                    },
                    readout_output,
                )| {
                    let speculative_outcome = if commit.draft_token_ids.is_empty() {
                        if is_deferred_verify_step {
                            verify_commits.push(SpeculativeVerificationCommit {
                                sequence_slot: commit.sequence_slot,
                                confirmed_token_count: 1,
                            });
                        }
                        None
                    } else {
                        let resolved = match SpeculativeVerifier::resolve_sampled_verification_rows(
                            commit.draft_token_ids.len(),
                            &readout_output.sampled_token_logits,
                        ) {
                            Ok(outcome) => {
                                let confirmed =
                                    u32::try_from(outcome.accepted_draft_count.saturating_add(1))
                                        .unwrap_or(1);
                                verify_commits.push(SpeculativeVerificationCommit {
                                    sequence_slot: commit.sequence_slot,
                                    confirmed_token_count: confirmed,
                                });
                                ResolvedSpeculativeOutcome::Verified(outcome)
                            }
                            Err(error) => {
                                verify_commits.push(SpeculativeVerificationCommit {
                                    sequence_slot: commit.sequence_slot,
                                    confirmed_token_count: 1,
                                });
                                ResolvedSpeculativeOutcome::Failed(error)
                            }
                        };
                        Some(resolved)
                    };
                    SequenceStepOutput {
                        sequence_index,
                        commit,
                        readout_output,
                        speculative_outcome,
                    }
                },
            )
            .collect();
        ResolvedStepOutputs {
            sequence_step_outputs,
            verify_commits,
        }
    }

    fn run_budgeted_mtp_draft_requests(
        &mut self,
        requests: &[MtpDraftSequence],
    ) -> Result<Vec<Option<SampledTokenLogit>>, InferenceEngineError<TBackend::Error>> {
        let mut outputs = Vec::with_capacity(requests.len());
        let mut chunk_start = 0_usize;
        while chunk_start < requests.len() {
            let mut chunk_end = chunk_start;
            let mut chunk_tokens = 0_usize;
            for request in requests.get(chunk_start..).unwrap_or_default() {
                let next_tokens = chunk_tokens.saturating_add(request.token_ids.len());
                if chunk_end > chunk_start && next_tokens > self.step_token_budget {
                    break;
                }
                chunk_tokens = next_tokens;
                chunk_end = chunk_end.saturating_add(1);
            }
            let chunk = requests.get(chunk_start..chunk_end).unwrap_or_default();
            outputs.extend(
                self.backend
                    .run_mtp_draft_step(chunk)
                    .map_err(InferenceEngineError::BackendStepFailed)?,
            );
            chunk_start = chunk_end;
        }
        Ok(outputs)
    }

    fn run_speculative_chain_passes(
        &mut self,
        max_draft: u32,
        draft_states: &mut [SequenceDraftState<TTokenConstraint>],
    ) -> Result<(), InferenceEngineError<TBackend::Error>> {
        for depth in 2..=max_draft {
            let mut spec_requests = Vec::new();
            let mut participated = vec![false; draft_states.len()];
            for (state, active) in draft_states.iter_mut().zip(&mut participated) {
                if let Some(&last_draft) = state.draft_token_ids.last()
                    && let Some(readout) = state.prepare_next_draft_readout()
                {
                    let pos_offset = depth.saturating_sub(2);
                    spec_requests.push(MtpDraftSequence {
                        sequence_slot: state.sequence_slot,
                        pages_source: state.pages_source.clone(),
                        first_mtp_position: state.base_cached_tokens.saturating_add(pos_offset),
                        token_ids: vec![last_draft],
                        commits_mtp_state: false,
                        reset_speculative_tail_from_committed: depth == 2,
                        draft_readout: Some(readout),
                    });
                    *active = true;
                }
            }
            if spec_requests.is_empty() {
                break;
            }
            let mut spec_outputs = self
                .backend
                .run_mtp_draft_step(&spec_requests)
                .map_err(InferenceEngineError::BackendStepFailed)?
                .into_iter();
            for (state, active) in draft_states.iter_mut().zip(participated) {
                if active {
                    state.record_draft_output(spec_outputs.next().flatten());
                }
            }
        }
        Ok(())
    }

    fn run_speculative_drafting(
        &mut self,
        token_counts: &[usize],
    ) -> Result<Vec<Option<SpeculativeVerifyPlan>>, InferenceEngineError<TBackend::Error>> {
        let mut draft_plans: Vec<Option<SpeculativeVerifyPlan>> =
            (0..self.admitted_sequences.len()).map(|_| None).collect();
        let max_draft = self.backend.max_speculative_draft_tokens();
        if max_draft == 0 {
            return Ok(draft_plans);
        }

        let sampling_modes: Vec<Option<RowSamplingMode>> = self
            .admitted_sequences
            .iter()
            .map(AdmittedSequence::gpu_speculative_sampling_mode)
            .collect();
        let is_pure_decode = self
            .admitted_sequences
            .iter()
            .zip(token_counts)
            .zip(&sampling_modes)
            .filter(|&((_, &count), _)| count > 0)
            .all(|((seq, &count), mode)| {
                count == 1 && mode.is_some() && seq.has_pending_mtp_confirmed_tokens()
            });

        let total_base_tokens: usize = token_counts.iter().copied().sum();
        let mut remaining_draft_budget = self.step_token_budget.saturating_sub(total_base_tokens);
        let mut d1_requests = Vec::new();
        let mut d1_state_indices: Vec<Option<usize>> = Vec::new();
        let mut draft_states: Vec<SequenceDraftState<TTokenConstraint>> = Vec::new();

        for (seq_idx, ((seq, &count), &sampling_mode)) in self
            .admitted_sequences
            .iter_mut()
            .zip(token_counts)
            .zip(&sampling_modes)
            .enumerate()
        {
            if count == 0 || !seq.has_pending_mtp_confirmed_tokens() {
                continue;
            }
            let budget = if is_pure_decode && remaining_draft_budget > 0 {
                let sequence_budget = seq
                    .speculative_draft_budget(max_draft, self.tokens_per_kv_page)
                    .min(remaining_draft_budget);
                remaining_draft_budget = remaining_draft_budget.saturating_sub(sequence_budget);
                sequence_budget
            } else {
                0
            };

            let (state_slot, draft_readout) = if budget > 0
                && let Some(mode) = sampling_mode
            {
                let mut state = seq.build_speculative_draft_state(seq_idx, budget, mode);
                let readout = state.prepare_next_draft_readout();
                let idx = draft_states.len();
                draft_states.push(state);
                (Some(idx), readout)
            } else {
                (None, None)
            };

            d1_requests.push(seq.build_committed_mtp_draft_request(draft_readout));
            d1_state_indices.push(state_slot);
        }

        if d1_requests.is_empty() {
            return Ok(draft_plans);
        }

        let handled_by_chain = self.try_run_mtp_draft_chain(&d1_requests, &mut draft_states)?;
        if !handled_by_chain {
            let d1_outputs = self.run_budgeted_mtp_draft_requests(&d1_requests)?;
            for (state_idx_opt, output) in d1_state_indices.into_iter().zip(d1_outputs) {
                if let Some(state_idx) = state_idx_opt
                    && let Some(state) = draft_states.get_mut(state_idx)
                {
                    state.record_draft_output(output);
                }
            }

            self.run_speculative_chain_passes(max_draft, &mut draft_states)?;
        }

        for state in draft_states {
            let seq_idx = state.sequence_index;
            if let Some(plan) = state.into_verify_plan()
                && let Some(slot) = draft_plans.get_mut(seq_idx)
            {
                *slot = Some(plan);
            }
        }
        Ok(draft_plans)
    }

    fn schedule_and_ensure_kv_pages(
        &mut self,
    ) -> Result<Vec<usize>, InferenceEngineError<TBackend::Error>> {
        let mut scheduled_token_counts = None;
        let mut result = Ok(());

        while result.is_ok() && scheduled_token_counts.is_none() {
            let token_counts = self.step_scheduler.token_counts_to_compute(
                &self
                    .admitted_sequences
                    .iter()
                    .map(AdmittedSequence::token_counts)
                    .collect::<Vec<SequenceTokenCounts>>(),
                self.pure_decode_streak,
            );
            let tokens_per_kv_page = self.tokens_per_kv_page;
            let kv_memory = &mut self.admission_controller.kv_memory;
            let mut allocated_all = true;
            let mut sequence_steps = self.admitted_sequences.iter_mut().zip(&token_counts);

            while result.is_ok()
                && allocated_all
                && let Some((admitted_sequence, &token_count)) = sequence_steps.next()
            {
                let required_kv_pages =
                    admitted_sequence.required_kv_page_count_after(token_count, tokens_per_kv_page);

                result = Self::allocate_missing_kv_pages_for_sequence(
                    admitted_sequence,
                    required_kv_pages,
                    kv_memory,
                )
                .map(|sequence_allocated| allocated_all = sequence_allocated);
            }

            result = result.and_then(|()| {
                if allocated_all {
                    self.preallocate_speculative_kv_pages(&token_counts)
                        .map(|()| {
                            scheduled_token_counts = Some(token_counts);
                        })
                } else {
                    self.admitted_sequences
                        .pop()
                        .into_iter()
                        .try_for_each(|victim| {
                            let PreemptedSequence {
                                pending_sequence,
                                releasable_memory:
                                    ReleasableSequenceMemory {
                                        private_reservation,
                                        referenced_node_path,
                                        retained_resume_snapshot_node,
                                    },
                                current_token_count,
                            } = victim.into_preempted();

                            self.admission_controller
                                .preempt_sequence(
                                    pending_sequence,
                                    private_reservation,
                                    &referenced_node_path,
                                    retained_resume_snapshot_node,
                                    current_token_count as u64,
                                )
                                .map_err(InferenceEngineError::SequenceReleaseFailed)
                        })
                        .and_then(|()| {
                            if self.admitted_sequences.is_empty() {
                                self.admission_controller
                                    .admit_queued_requests()
                                    .map_err(InferenceEngineError::SequenceReleaseFailed)
                                    .map(|admitted_requests| {
                                        self.admitted_sequences.extend(
                                            admitted_requests.into_iter().map(|admitted_request| {
                                                AdmittedSequence::new(
                                                    admitted_request,
                                                    self.backend.vocabulary_token_ids(),
                                                )
                                            }),
                                        );
                                    })
                            } else {
                                Ok(())
                            }
                        })
                }
            });
        }

        result.map(|()| scheduled_token_counts.unwrap_or_default())
    }

    fn submit_for_admission(
        &mut self,
        pending_sequence: PendingSequence<TTokenConstraint>,
        AdmissionDemand {
            worst_case_tokens,
            initial_tokens,
            private_snapshot_kv_pages,
        }: AdmissionDemand,
    ) -> Result<Result<(), EngineError<TBackend>>, EngineError<TBackend>> {
        self.admission_controller
            .submit(
                pending_sequence,
                worst_case_tokens,
                initial_tokens,
                private_snapshot_kv_pages,
            )
            .map_err(InferenceEngineError::AdmissionControllerFailedOnSubmission)
            .map(|submission| {
                submission
                    .map_err(InferenceEngineError::SubmissionRejected)
                    .map(|submission_outcome| {
                        if let SubmissionOutcome::Admitted(admitted_request) = submission_outcome {
                            self.admitted_sequences.push(AdmittedSequence::new(
                                admitted_request,
                                self.backend.vocabulary_token_ids(),
                            ));
                        }

                        self.next_arrival_index = self.next_arrival_index.saturating_add(1);
                    })
            })
    }

    fn try_run_mtp_draft_chain(
        &mut self,
        d1_requests: &[MtpDraftSequence],
        draft_states: &mut [SequenceDraftState<TTokenConstraint>],
    ) -> Result<bool, InferenceEngineError<TBackend::Error>> {
        let first_budget = draft_states
            .first()
            .map_or(0, |SequenceDraftState { draft_budget, .. }| *draft_budget);
        let total_d1_tokens: usize = d1_requests
            .iter()
            .map(|MtpDraftSequence { token_ids, .. }| token_ids.len())
            .sum();
        let all_uniform_unconstrained = first_budget >= 2
            && d1_requests.len() == draft_states.len()
            && total_d1_tokens <= self.step_token_budget
            && draft_states.iter().all(
                |SequenceDraftState {
                     draft_budget,
                     constraint,
                     single_use_token_ids,
                     ..
                 }| {
                    *draft_budget == first_budget
                        && matches!(constraint, OutputConstraint::Unconstrained)
                        && single_use_token_ids.len() <= 1
                },
            );
        let Some(chain_depth) = all_uniform_unconstrained
            .then(|| u32::try_from(first_budget).ok().and_then(NonZeroU32::new))
            .flatten()
        else {
            return Ok(false);
        };

        let chain_requests: Vec<MtpDraftChainSequence> = d1_requests
            .iter()
            .zip(draft_states.iter())
            .map(|(initial_step, state)| MtpDraftChainSequence {
                initial_step: initial_step.clone(),
                single_use_token_id: state.single_use_token_ids.first().copied(),
            })
            .collect();
        self.backend
            .run_mtp_draft_chain(&chain_requests, chain_depth)
            .map_err(InferenceEngineError::BackendStepFailed)
            .map(|maybe_outputs| {
                maybe_outputs.is_some_and(
                    |MtpDraftChainOutput {
                         per_sequence_drafts,
                     }| {
                        for (state, seq_outputs) in draft_states.iter_mut().zip(per_sequence_drafts)
                        {
                            for (depth_idx, output) in seq_outputs.into_iter().enumerate() {
                                if depth_idx == 0 {
                                    state.record_draft_output(output);
                                } else if !state.stopped_drafting {
                                    let _: Option<_> = state.prepare_next_draft_readout();
                                    state.record_draft_output(output);
                                }
                            }
                        }
                        true
                    },
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::collections::VecDeque;
    use std::convert::Infallible;
    use std::io;
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::backend::Backend;
    use mist_backend::backend_profile::BackendProfile;
    use mist_backend::backend_step::BackendStep;
    use mist_backend::backend_step_output::BackendStepOutput;
    use mist_backend::mtp_draft_chain_output::MtpDraftChainOutput;
    use mist_backend::mtp_draft_chain_sequence::MtpDraftChainSequence;
    use mist_backend::mtp_draft_sequence::MtpDraftSequence;
    use mist_backend::scheduled_sequence::ScheduledSequence;
    use mist_backend::sequence_pages_source::SequencePagesSource;
    use mist_backend::sequence_readout::SequenceReadout;
    use mist_backend::sequence_readout_output::SequenceReadoutOutput;
    use mist_backend::speculative_verification_commit::SpeculativeVerificationCommit;
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_backend_reference::synthetic_reference_transformer::SyntheticReferenceTransformer;
    use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
    use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;
    use mist_speculative_verification::speculative_verification_error::SpeculativeVerificationError;
    use mist_step_scheduler::decision_prefill_deferral_policy::DecisionPrefillDeferralPolicy;
    use mist_token_byte_table::token_byte_table::TokenByteTable;
    use mist_token_byte_table::token_bytes::TokenBytes;
    use mist_token_constraint::grammar_capture::GrammarCapture;
    use mist_token_constraint::output_grammar::OutputGrammar;
    use mist_token_constraint::token_constraint::TokenConstraint;
    use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
    use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
    use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
    use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
    use mist_token_sampler::finite_logits::FiniteLogits;
    use mist_token_sampler::finite_logits_error::FiniteLogitsError;
    use mist_token_sampler::highest_logit::HighestLogit;
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::sampler_logit_readout::SamplerLogitReadout;
    use mist_token_sampler::token_log_probability::TokenLogProbability;
    use mist_token_sampler::token_logit::TokenLogit;
    use mist_token_sampler::token_sampler::TokenSampler;
    use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;
    use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
    use mist_tokenizer_fixtures::tiny_token_byte_table::tiny_token_byte_table;

    use super::InferenceEngine;
    use crate::decision_scheduling_policy::DecisionSchedulingPolicy;
    use crate::generated_token::GeneratedToken;
    use crate::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
    use crate::generation_ending::GenerationEnding;
    use crate::generation_event::GenerationEvent;
    use crate::generation_failure::GenerationFailure;
    use crate::generation_id::GenerationId;
    use crate::generation_outcome::GenerationOutcome;
    use crate::generation_request::GenerationRequest;
    use crate::inference_engine_error::InferenceEngineError;
    use crate::inference_engine_plan::InferenceEnginePlan;
    use crate::log_probability_request::LogProbabilityRequest;
    use crate::output_constraint::OutputConstraint;
    use crate::output_token::OutputToken;

    fn planned(
        capacity_plan: &CapacityPlan,
        backend_profile: &BackendProfile,
    ) -> InferenceEnginePlan {
        InferenceEnginePlan::new::<Infallible>(capacity_plan, backend_profile).unwrap()
    }

    fn engine(
        model: SyntheticReferenceTransformer,
    ) -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        engine_restricted_to(model, tiny_vocabulary_token_ids())
    }

    fn engine_restricted_to(
        SyntheticReferenceTransformer { transformer }: SyntheticReferenceTransformer,
        vocabulary_token_ids: AllowedTokenIdSet,
    ) -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        InferenceEngine::new(
            ReferenceBackend::new(
                transformer,
                tiny_backend_profile(),
                Arc::new(vocabulary_token_ids),
            )
            .unwrap(),
            &planned(&tiny_capacity_plan(), &tiny_backend_profile()),
        )
        .unwrap()
    }

    fn tiny_vocabulary_token_ids() -> AllowedTokenIdSet {
        tiny_token_byte_table().unwrap().vocabulary_token_ids()
    }

    fn tiny_engine() -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        engine(SyntheticReferenceTransformer::load_tiny_hybrid().unwrap())
    }

    fn greedy_request(
        prompt_token_ids: Vec<u32>,
        max_generated_token_count: usize,
        stop_token_ids: BTreeSet<u32>,
    ) -> GenerationRequest<LlguidanceTokenConstraint> {
        GenerationRequest {
            prompt_token_ids,
            max_generated_token_count: NonZeroUsize::new(max_generated_token_count).unwrap(),
            stop_token_ids,
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: Box::new(GreedySampler),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request: LogProbabilityRequest::Omitted,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        }
    }

    fn grammar_request(
        prompt_token_ids: Vec<u32>,
        token_byte_table: &TokenByteTable,
        end_of_generation_token_id: u32,
        pattern: &str,
    ) -> GenerationRequest<LlguidanceTokenConstraint> {
        GenerationRequest {
            output_constraint: OutputConstraint::Constrained {
                token_constraint: LlguidanceTokenConstraintFactory::new(
                    token_byte_table,
                    &EndOfGenerationTokenIds::new(end_of_generation_token_id, []),
                )
                .unwrap()
                .compile(&OutputGrammar::RegularExpression {
                    pattern: pattern.to_owned(),
                })
                .unwrap(),
            },
            ..greedy_request(
                prompt_token_ids,
                5,
                BTreeSet::from([end_of_generation_token_id]),
            )
        }
    }

    fn events_until_generations_end(
        engine: &mut InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint>,
        generation_count: usize,
    ) -> Vec<GenerationEvent<LlguidanceTokenConstraintError>> {
        let mut events = Vec::new();

        while events
            .iter()
            .filter(|event| matches!(event, GenerationEvent::Ended { .. }))
            .count()
            < generation_count
        {
            events.extend(engine.step().unwrap().generation_events);
        }

        events
    }

    fn generated_token_ids(
        events: &[GenerationEvent<LlguidanceTokenConstraintError>],
        generation_id: GenerationId,
    ) -> Vec<u32> {
        events
            .iter()
            .filter_map(|event| match event {
                GenerationEvent::TokenGenerated {
                    generation_id: event_generation_id,
                    output_token,
                } if *event_generation_id == generation_id => {
                    Some(output_token.generated_token.token_id)
                }
                _ => None,
            })
            .collect()
    }

    fn speculative_backend_profile() -> BackendProfile {
        let mut profile = tiny_backend_profile();
        profile.tokens_per_kv_page = NonZeroU64::new(8).unwrap();
        profile.max_kv_pages_per_sequence = 8;
        profile.step_token_budget = NonZeroU64::new(64).unwrap();
        profile.batch_row_capacity = 4;
        profile
    }

    fn speculative_engine_plan() -> InferenceEnginePlan {
        let profile = speculative_backend_profile();
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 32,
            kv_page_count: 32,
            step_token_budget: 64,
            batch_row_capacity: 4,
            max_kv_pages_per_sequence: 8,
            served_context_tokens: 64,
            ..tiny_capacity_plan()
        };
        planned(&capacity_plan, &profile)
    }

    fn sampled_tok(token_id: u32) -> SampledTokenLogit {
        SampledTokenLogit::Sampled(TokenLogit {
            token_id,
            logit: 1.0,
        })
    }

    fn accepted_tok(token_id: u32) -> SampledTokenLogit {
        SampledTokenLogit::AcceptedDraft(TokenLogit {
            token_id,
            logit: 1.0,
        })
    }

    fn empty_output() -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn sampled_output(rows: Vec<SampledTokenLogit>) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: rows,
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn highest_output(token_id: u32) -> SequenceReadoutOutput {
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                token_id,
                logit: 1.0,
            })],
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn scripted_constrained_request(
        fail_mask_after: Option<usize>,
        fail_consume_after: Option<usize>,
        max_generated: usize,
    ) -> GenerationRequest<ScriptedConstraint> {
        GenerationRequest {
            prompt_token_ids: vec![1, 2],
            max_generated_token_count: NonZeroUsize::new(max_generated).unwrap(),
            stop_token_ids: BTreeSet::new(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: Box::new(GreedySampler),
            output_constraint: OutputConstraint::Constrained {
                token_constraint: ScriptedConstraint {
                    fail_mask_after,
                    fail_consume_after,
                    mask_calls: 0,
                    consume_calls: 0,
                },
            },
            log_probability_request: LogProbabilityRequest::Omitted,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        }
    }

    fn scripted_unconstrained_request(
        max_generated: usize,
        log_probability_request: LogProbabilityRequest,
    ) -> GenerationRequest<ScriptedConstraint> {
        GenerationRequest {
            prompt_token_ids: vec![1, 2],
            max_generated_token_count: NonZeroUsize::new(max_generated).unwrap(),
            stop_token_ids: BTreeSet::new(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: Box::new(GreedySampler),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        }
    }

    #[derive(Debug)]
    struct CompleteStepFailingBackend {
        profile: BackendProfile,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    }

    impl Backend for CompleteStepFailingBackend {
        type Error = io::Error;
        type PendingStep = ();

        fn complete_step(
            &mut self,
            (): Self::PendingStep,
        ) -> Result<BackendStepOutput, Self::Error> {
            Err(io::Error::other("simulated complete_step failure"))
        }

        fn embedding_row_count(&self) -> u32 {
            16
        }

        fn enqueue_step(&mut self, _step: &BackendStep) -> Result<Self::PendingStep, Self::Error> {
            Ok(())
        }

        fn profile(&self) -> BackendProfile {
            self.profile
        }

        fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
            &self.vocabulary_token_ids
        }
    }

    #[derive(Debug)]
    struct FailingMaskConstraint;

    impl TokenConstraint for FailingMaskConstraint {
        type Error = io::Error;

        fn captures_after(&self, _reported_capture_count: usize) -> Vec<GrammarCapture> {
            Vec::new()
        }

        fn compute_allowed_token_ids(&mut self) -> Result<AllowedTokenIdSet, Self::Error> {
            Err(io::Error::other("simulated constraint mask failure"))
        }

        fn consume_token_id(&mut self, _token_id: u32) -> Result<(), Self::Error> {
            Ok(())
        }

        fn independent_copy(&self) -> Self {
            Self
        }
    }

    #[derive(Debug)]
    struct ScriptedSpeculativeBackend {
        profile: BackendProfile,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
        max_draft: u32,
        max_selected_logit_columns: usize,
        draft_responses: VecDeque<Result<Vec<Option<SampledTokenLogit>>, &'static str>>,
        chain_responses: VecDeque<Result<Option<MtpDraftChainOutput>, &'static str>>,
        step_responses: VecDeque<Vec<SequenceReadoutOutput>>,
        fail_commit: bool,
        recorded_commits: Vec<Vec<SpeculativeVerificationCommit>>,
    }

    impl ScriptedSpeculativeBackend {
        fn new(
            max_draft: u32,
            draft_responses: Vec<Vec<Option<SampledTokenLogit>>>,
            step_responses: Vec<Vec<SequenceReadoutOutput>>,
        ) -> Self {
            Self {
                profile: speculative_backend_profile(),
                vocabulary_token_ids: Arc::new(tiny_vocabulary_token_ids()),
                max_draft,
                max_selected_logit_columns: usize::MAX,
                draft_responses: draft_responses.into_iter().map(Ok).collect(),
                chain_responses: VecDeque::new(),
                step_responses: step_responses.into(),
                fail_commit: false,
                recorded_commits: Vec::new(),
            }
        }
    }

    impl Backend for ScriptedSpeculativeBackend {
        type Error = io::Error;
        type PendingStep = Vec<SequenceReadoutOutput>;

        fn commit_speculative_verification(
            &mut self,
            commits: &[SpeculativeVerificationCommit],
        ) -> Result<(), Self::Error> {
            if self.fail_commit {
                return Err(io::Error::other("simulated verify commit failure"));
            }
            self.recorded_commits.push(commits.to_vec());
            Ok(())
        }

        fn complete_step(
            &mut self,
            pending_step: Self::PendingStep,
        ) -> Result<BackendStepOutput, Self::Error> {
            Ok(BackendStepOutput {
                sequences: pending_step,
            })
        }

        fn embedding_row_count(&self) -> u32 {
            16
        }

        fn enqueue_step(
            &mut self,
            BackendStep { sequences }: &BackendStep,
        ) -> Result<Self::PendingStep, Self::Error> {
            if let Some(scripted) = self.step_responses.pop_front() {
                return Ok(scripted);
            }
            Ok(sequences
                .iter()
                .map(|ScheduledSequence { readout, .. }| match readout {
                    SequenceReadout::Nothing => empty_output(),
                    SequenceReadout::LastNewTokenHighestVocabularyLogit
                    | SequenceReadout::LastNewTokenFilteredArgmaxAndLogit { .. } => {
                        highest_output(2)
                    }
                    SequenceReadout::LastNewTokenSampled { .. } => {
                        sampled_output(vec![sampled_tok(2)])
                    }
                    SequenceReadout::LastNewTokenSelectedLogits { token_ids } => {
                        SequenceReadoutOutput {
                            vectors: Vec::new(),
                            highest_vocabulary_logits: Vec::new(),
                            sampled_token_logits: Vec::new(),
                            selected_token_logit_rows: vec![
                                token_ids
                                    .iter()
                                    .map(|&token_id| TokenLogit {
                                        token_id,
                                        logit: 1.0,
                                    })
                                    .collect(),
                            ],
                        }
                    }
                    SequenceReadout::EveryNewTokenSpeculativeVerify { rows } => {
                        sampled_output(vec![sampled_tok(2); rows.len()])
                    }
                    SequenceReadout::LastNewTokenLogits | SequenceReadout::EveryNewTokenLogits => {
                        SequenceReadoutOutput {
                            vectors: vec![vec![1.0; 16]],
                            highest_vocabulary_logits: Vec::new(),
                            sampled_token_logits: Vec::new(),
                            selected_token_logit_rows: Vec::new(),
                        }
                    }
                })
                .collect())
        }

        fn max_selected_logit_columns(&self) -> usize {
            self.max_selected_logit_columns
        }

        fn max_speculative_draft_tokens(&self) -> u32 {
            self.max_draft
        }

        fn profile(&self) -> BackendProfile {
            self.profile
        }

        fn run_mtp_draft_chain(
            &mut self,
            _sequences: &[MtpDraftChainSequence],
            _chain_depth: NonZeroU32,
        ) -> Result<Option<MtpDraftChainOutput>, Self::Error> {
            self.chain_responses
                .pop_front()
                .unwrap_or(Ok(None))
                .map_err(io::Error::other)
        }

        fn run_mtp_draft_step(
            &mut self,
            sequences: &[MtpDraftSequence],
        ) -> Result<Vec<Option<SampledTokenLogit>>, Self::Error> {
            match self.draft_responses.pop_front() {
                Some(Ok(outputs)) => Ok(outputs),
                Some(Err(message)) => Err(io::Error::other(message)),
                None => Ok(vec![None; sequences.len()]),
            }
        }

        fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
            &self.vocabulary_token_ids
        }
    }

    #[derive(Clone, Debug)]
    struct ScriptedConstraint {
        fail_mask_after: Option<usize>,
        fail_consume_after: Option<usize>,
        mask_calls: usize,
        consume_calls: usize,
    }

    impl TokenConstraint for ScriptedConstraint {
        type Error = io::Error;

        fn captures_after(&self, _reported_capture_count: usize) -> Vec<GrammarCapture> {
            Vec::new()
        }

        fn compute_allowed_token_ids(&mut self) -> Result<AllowedTokenIdSet, Self::Error> {
            let call = self.mask_calls;
            self.mask_calls = self.mask_calls.saturating_add(1);
            if self.fail_mask_after.is_some_and(|limit| call >= limit) {
                Err(io::Error::other("scripted mask failure"))
            } else {
                Ok(tiny_vocabulary_token_ids())
            }
        }

        fn consume_token_id(&mut self, _token_id: u32) -> Result<(), Self::Error> {
            let call = self.consume_calls;
            self.consume_calls = self.consume_calls.saturating_add(1);
            if self.fail_consume_after.is_some_and(|limit| call >= limit) {
                Err(io::Error::other("scripted consume failure"))
            } else {
                Ok(())
            }
        }

        fn independent_copy(&self) -> Self {
            self.clone()
        }
    }

    #[derive(Debug)]
    struct StubTopKTopPSampler(TopKTopPSpec);

    impl TokenSampler for StubTopKTopPSampler {
        fn logit_readout(&self) -> SamplerLogitReadout {
            SamplerLogitReadout::TopKTopPSampled(self.0)
        }

        fn sample(&self, logits: &FiniteLogits, _sequence_position: u32) -> TokenLogit {
            logits.first()
        }
    }

    #[test]
    fn generation_is_identical_alone_and_batched_with_another() {
        let mut alone = tiny_engine();
        let alone_id = alone
            .submit_generation(greedy_request(vec![1, 2, 3], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let alone_events = events_until_generations_end(&mut alone, 1);
        let mut batched = tiny_engine();
        let batched_id = batched
            .submit_generation(greedy_request(vec![1, 2, 3], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();

        batched
            .submit_generation(greedy_request(vec![4], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();

        let batched_events = events_until_generations_end(&mut batched, 2);

        assert_eq!(
            generated_token_ids(&batched_events, batched_id),
            generated_token_ids(&alone_events, alone_id)
        );
    }

    #[test]
    fn generation_ends_once_its_max_generated_token_count_is_reached() {
        let mut engine = tiny_engine();
        let generation_id = engine
            .submit_generation(greedy_request(vec![1], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 1);

        assert!(matches!(
            (
                generated_token_ids(&events, generation_id).len(),
                events.last()
            ),
            (
                2,
                Some(GenerationEvent::Ended {
                    outcome: GenerationOutcome::Finished {
                        ending: GenerationEnding::MaxGeneratedTokenCountReached
                    },
                    ..
                })
            )
        ));
    }

    #[test]
    fn generation_ends_when_it_generates_a_stop_token() {
        let mut unstopped = tiny_engine();
        let unstopped_id = unstopped
            .submit_generation(greedy_request(vec![1], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let first_token_id = generated_token_ids(
            &events_until_generations_end(&mut unstopped, 1),
            unstopped_id,
        )
        .into_iter()
        .next()
        .unwrap();
        let mut engine = tiny_engine();

        engine
            .submit_generation(greedy_request(vec![1], 2, BTreeSet::from([first_token_id])))
            .unwrap()
            .unwrap();

        assert!(matches!(
            events_until_generations_end(&mut engine, 1).as_slice(),
            [GenerationEvent::Ended {
                outcome: GenerationOutcome::Finished {
                    ending: GenerationEnding::StopTokenGenerated {
                        stop_token: GeneratedToken { token_id, .. },
                    },
                },
                ..
            }] if *token_id == first_token_id
        ));
    }

    #[test]
    fn queued_generation_starts_once_an_admitted_generation_ends() {
        let mut engine = tiny_engine();

        for _ in 0..3 {
            engine
                .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
                .unwrap()
                .unwrap();
        }

        assert_eq!(
            events_until_generations_end(&mut engine, 3)
                .iter()
                .filter(|event| matches!(
                    event,
                    GenerationEvent::Ended {
                        outcome: GenerationOutcome::Finished { .. },
                        ..
                    }
                ))
                .count(),
            3
        );
    }

    #[test]
    fn non_finite_logits_fail_only_their_own_generation() {
        let mut engine = engine(
            SyntheticReferenceTransformer::load_tiny_untied_with_non_finite_embedding_row(5)
                .unwrap(),
        );
        let failing_id = engine
            .submit_generation(greedy_request(vec![5], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let finishing_id = engine
            .submit_generation(greedy_request(vec![1], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 2);

        assert_eq!(
            [failing_id, finishing_id].map(|generation_id| {
                events.iter().any(|event| match event {
                    GenerationEvent::Ended {
                        generation_id: event_generation_id,
                        outcome:
                            GenerationOutcome::Failed {
                                failure: GenerationFailure::Sampling(_),
                            },
                    } => *event_generation_id == generation_id,
                    _ => false,
                })
            }),
            [true, false]
        );
    }

    #[test]
    fn prompt_token_outside_the_embedding_is_rejected() {
        assert!(matches!(
            tiny_engine().submit_generation(greedy_request(vec![1, 32], 1, BTreeSet::new())),
            Ok(Err(InferenceEngineError::PromptTokenIdOutsideEmbedding {
                token_id: 32,
                embedding_row_count: 32
            }))
        ));
    }

    #[test]
    fn prompt_token_id_the_vocabulary_assigns_no_token_is_rejected() {
        let mut engine = engine_restricted_to(
            SyntheticReferenceTransformer::load_tiny_hybrid().unwrap(),
            AllowedTokenIdSet {
                bit_words: vec![u32::MAX ^ 1_u32.checked_shl(7).unwrap()],
            },
        );

        assert!(matches!(
            engine.submit_generation(greedy_request(vec![1, 7], 1, BTreeSet::new())),
            Ok(Err(InferenceEngineError::PromptTokenIdUnassigned {
                token_id: 7
            }))
        ));
    }

    #[test]
    fn backend_of_another_profile_than_its_plan_is_rejected() {
        assert!(matches!(
            InferenceEngine::<_, LlguidanceTokenConstraint>::new(
                ReferenceBackend::new(
                    SyntheticReferenceTransformer::load_tiny_hybrid()
                        .unwrap()
                        .transformer,
                    tiny_backend_profile(),
                    Arc::new(tiny_vocabulary_token_ids()),
                )
                .unwrap(),
                &planned(
                    &tiny_capacity_plan(),
                    &BackendProfile {
                        batch_row_capacity: 1,
                        ..tiny_backend_profile()
                    },
                ),
            ),
            Err(InferenceEngineError::BackendProfileDiffersFromPlan { .. })
        ));
    }

    #[test]
    fn backend_without_the_planned_batch_rows_fails_the_step() {
        let backend_profile = BackendProfile {
            batch_row_capacity: 0,
            ..tiny_backend_profile()
        };
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&tiny_capacity_plan(), &backend_profile),
        )
        .unwrap();

        engine
            .submit_generation(greedy_request(vec![1], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();

        assert!(matches!(
            engine.step(),
            Err(InferenceEngineError::BackendStepFailed(_))
        ));
    }

    #[test]
    fn generation_never_samples_a_token_id_outside_the_vocabulary() {
        let mut unrestricted = tiny_engine();
        let unrestricted_id = unrestricted
            .submit_generation(greedy_request(vec![1], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let unrestricted_token_id = *generated_token_ids(
            &events_until_generations_end(&mut unrestricted, 1),
            unrestricted_id,
        )
        .first()
        .unwrap();
        let vocabulary_token_ids = AllowedTokenIdSet {
            bit_words: vec![u32::MAX ^ 1_u32.checked_shl(unrestricted_token_id).unwrap()],
        };
        let mut restricted = engine_restricted_to(
            SyntheticReferenceTransformer::load_tiny_hybrid().unwrap(),
            vocabulary_token_ids.clone(),
        );
        let restricted_id = restricted
            .submit_generation(greedy_request(vec![1], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let restricted_token_id = *generated_token_ids(
            &events_until_generations_end(&mut restricted, 1),
            restricted_id,
        )
        .first()
        .unwrap();

        assert_eq!(
            [
                restricted_token_id == unrestricted_token_id,
                vocabulary_token_ids.contains(restricted_token_id)
            ],
            [false, true]
        );
    }

    #[test]
    fn empty_prompt_is_rejected() {
        assert!(matches!(
            tiny_engine().submit_generation(greedy_request(Vec::new(), 1, BTreeSet::new())),
            Ok(Err(InferenceEngineError::EmptyPrompt))
        ));
    }

    #[test]
    fn request_longer_than_one_sequence_can_hold_is_rejected() {
        assert!(matches!(
            tiny_engine().submit_generation(greedy_request(vec![1], 6, BTreeSet::new())),
            Ok(Err(InferenceEngineError::SubmissionRejected(_)))
        ));
    }

    #[test]
    fn worst_case_token_count_overflow_is_rejected() {
        assert!(matches!(
            tiny_engine().submit_generation(greedy_request(vec![1], usize::MAX, BTreeSet::new())),
            Ok(Err(
                InferenceEngineError::WorstCaseTokenCountOverflow { .. }
            ))
        ));
    }

    #[test]
    fn repeated_prompt_resumes_from_its_resumable_prefix_with_identical_tokens() {
        let mut engine = tiny_engine();
        let first_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let first_events = events_until_generations_end(&mut engine, 1);
        let first_forwarded_token_count = engine.backend.forwarded_token_count();
        let second_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_events = events_until_generations_end(&mut engine, 1);

        assert_eq!(
            generated_token_ids(&second_events, second_id),
            generated_token_ids(&first_events, first_id)
        );
        assert!(
            engine.backend.forwarded_token_count() - first_forwarded_token_count
                < first_forwarded_token_count
        );
    }

    #[test]
    fn identical_prompts_in_flight_generate_identical_tokens() {
        let mut engine = tiny_engine();
        let first_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 2);

        assert_eq!(
            generated_token_ids(&events, second_id),
            generated_token_ids(&events, first_id)
        );
    }

    #[test]
    fn grammar_decides_every_generated_token() {
        let token_byte_table = TokenByteTable {
            entries: (0..31)
                .map(|offset| TokenBytes::text(vec![b'a' + offset]))
                .chain([TokenBytes::Control {
                    content: "<end>".to_owned(),
                }])
                .collect(),
        };
        let mut engine = tiny_engine();
        let generation_id = engine
            .submit_generation(grammar_request(vec![1], &token_byte_table, 31, "ab"))
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 1);

        assert!(matches!(
            (
                generated_token_ids(&events, generation_id).as_slice(),
                events.last()
            ),
            (
                [0, 1],
                Some(GenerationEvent::Ended {
                    outcome: GenerationOutcome::Finished {
                        ending: GenerationEnding::StopTokenGenerated {
                            stop_token: GeneratedToken { token_id: 31, .. },
                        },
                    },
                    ..
                })
            )
        ));
    }

    #[test]
    fn grammar_that_allows_no_token_of_the_model_fails_its_generation() {
        let token_byte_table = TokenByteTable {
            entries: (0..32)
                .map(|index| TokenBytes::text(format!("x{index}").into_bytes()))
                .chain([
                    TokenBytes::text(b"a".to_vec()),
                    TokenBytes::Control {
                        content: "<end>".to_owned(),
                    },
                ])
                .collect(),
        };
        let mut engine = tiny_engine();

        engine
            .submit_generation(grammar_request(vec![1], &token_byte_table, 33, "a"))
            .unwrap()
            .unwrap();

        assert!(matches!(
            events_until_generations_end(&mut engine, 1).as_slice(),
            [GenerationEvent::Ended {
                outcome: GenerationOutcome::Failed {
                    failure: GenerationFailure::Sampling(FiniteLogitsError::NoAllowedTokenId)
                },
                ..
            }]
        ));
    }

    #[test]
    fn greedy_token_carries_the_highest_log_probability() {
        let mut engine = tiny_engine();

        engine
            .submit_generation(GenerationRequest {
                log_probability_request: LogProbabilityRequest::Included { top_count: 2 },
                ..greedy_request(vec![1], 1, BTreeSet::new())
            })
            .unwrap()
            .unwrap();

        assert!(matches!(
            events_until_generations_end(&mut engine, 1).first(),
            Some(GenerationEvent::TokenGenerated {
                output_token:
                    OutputToken {
                        generated_token:
                            GeneratedToken {
                                log_probabilities:
                                    GeneratedTokenLogProbabilities::Included { sampled, top },
                                ..
                            },
                        ..
                    },
                ..
            }) if top.len() == 2 && top.first() == Some(sampled)
        ));
    }

    #[test]
    fn occupancy_counts_admitted_and_queued_generations() {
        let mut engine = tiny_engine();

        for _ in 0..3 {
            engine
                .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
                .unwrap()
                .unwrap();
        }

        assert_eq!(
            [
                engine.occupancy().admitted_generations,
                engine.occupancy().queued_requests
            ],
            [2, 1]
        );
    }

    #[test]
    fn cancelling_admitted_and_queued_generations_releases_capacity() {
        let mut engine = tiny_engine();
        let first_id = engine
            .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_id = engine
            .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let third_id = engine
            .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();

        engine.cancel_generation(third_id).unwrap();
        assert_eq!(engine.occupancy().queued_requests, 0);

        let fourth_id = engine
            .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();
        engine.cancel_generation(first_id).unwrap();
        assert_eq!(
            [
                engine.occupancy().admitted_generations,
                engine.occupancy().queued_requests
            ],
            [2, 0]
        );

        engine.cancel_generation(second_id).unwrap();
        engine.cancel_generation(fourth_id).unwrap();
        engine.cancel_generation(first_id).unwrap();
        assert!(!engine.has_work());
    }

    #[test]
    fn demand_paged_decode_triggers_lifo_preemption_and_preserves_exact_tokens() {
        let mut solo = tiny_engine();
        let solo_id = solo
            .submit_generation(greedy_request(vec![4, 3, 2, 1], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let expected_second_tokens =
            generated_token_ids(&events_until_generations_end(&mut solo, 1), solo_id);

        let mut engine = tiny_engine();
        let first_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_id = engine
            .submit_generation(greedy_request(vec![4, 3, 2, 1], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();

        assert_eq!(
            [
                engine.occupancy().admitted_generations,
                engine.occupancy().queued_requests
            ],
            [2, 0]
        );

        let events = events_until_generations_end(&mut engine, 2);

        assert_eq!(generated_token_ids(&events, first_id).len(), 2);
        assert_eq!(
            generated_token_ids(&events, second_id),
            expected_second_tokens
        );
        assert!(!engine.has_work());
    }

    #[test]
    fn active_decode_produces_a_token_every_step_during_concurrent_prefill() {
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 8,
            kv_page_count: 8,
            step_token_budget: 4,
            ..tiny_capacity_plan()
        };
        let backend_profile = BackendProfile {
            step_token_budget: NonZeroU64::MIN.saturating_add(3),
            ..tiny_backend_profile()
        };
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&capacity_plan, &backend_profile),
        )
        .unwrap();
        let decode_id = engine
            .submit_generation(greedy_request(vec![1], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();

        let first_step = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&first_step, decode_id).len(), 1);

        let prefill_id = engine
            .submit_generation(greedy_request(vec![2, 3, 4, 5], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();

        let second_step = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&second_step, decode_id).len(), 1);
        assert_eq!(generated_token_ids(&second_step, prefill_id).len(), 0);

        let third_step = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&third_step, decode_id).len(), 1);
        assert_eq!(generated_token_ids(&third_step, prefill_id).len(), 1);
        assert!(!engine.has_work());
    }

    #[test]
    fn single_sequence_preemption_under_unified_pool_readmits_and_finishes() {
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 4,
            kv_page_count: 4,
            ..tiny_capacity_plan()
        };
        let backend_profile = tiny_backend_profile();
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&capacity_plan, &backend_profile),
        )
        .unwrap();
        let generation_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 1);

        assert_eq!(generated_token_ids(&events, generation_id).len(), 2);
        assert!(!engine.has_work());
        assert_eq!(
            engine.occupancy().kv_memory.unreserved_kv_pages
                + engine.occupancy().kv_memory.evictable_kv_pages,
            4
        );
    }

    #[test]
    fn backend_step_failure_releases_planned_state_snapshot_storage() {
        let backend_profile = BackendProfile {
            batch_row_capacity: 0,
            ..tiny_backend_profile()
        };
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&tiny_capacity_plan(), &backend_profile),
        )
        .unwrap();

        engine
            .submit_generation(greedy_request(vec![1, 2], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let unreserved_before_step = engine.occupancy().kv_memory.unreserved_kv_pages;

        assert!(matches!(
            engine.step(),
            Err(InferenceEngineError::BackendStepFailed(_))
        ));
        assert_eq!(
            engine.occupancy().kv_memory.unreserved_kv_pages,
            unreserved_before_step
        );
    }

    #[test]
    fn cancelling_a_prefix_resuming_generation_before_its_first_step_releases_snapshot_pin() {
        let mut engine = tiny_engine();
        let _warm_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let _warm_events = events_until_generations_end(&mut engine, 1);

        let cancelled_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        engine.cancel_generation(cancelled_id).unwrap();

        let fresh_id = engine
            .submit_generation(greedy_request(vec![6, 7, 8, 9, 10], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let fresh_events = events_until_generations_end(&mut engine, 1);

        assert_eq!(generated_token_ids(&fresh_events, fresh_id).len(), 1);
        assert!(!engine.has_work());
    }

    #[test]
    fn engine_without_generations_has_no_work() {
        assert!(!tiny_engine().has_work());
    }

    #[test]
    fn log_probabilities_exclude_unassigned_padding_tokens_from_normalizer_and_top_k() {
        let allowed_vocabulary = AllowedTokenIdSet {
            bit_words: vec![0b0000_0111],
        };
        let mut engine = engine_restricted_to(
            SyntheticReferenceTransformer::load_tiny_hybrid().unwrap(),
            allowed_vocabulary,
        );
        let generation_id = engine
            .submit_generation(GenerationRequest {
                log_probability_request: LogProbabilityRequest::Included { top_count: 10 },
                ..greedy_request(vec![1], 1, BTreeSet::new())
            })
            .unwrap()
            .unwrap();
        let events = events_until_generations_end(&mut engine, 1);

        let log_probs = events
            .into_iter()
            .find_map(|event| match event {
                GenerationEvent::TokenGenerated {
                    generation_id: event_generation_id,
                    output_token:
                        OutputToken {
                            generated_token:
                                GeneratedToken {
                                    log_probabilities:
                                        GeneratedTokenLogProbabilities::Included { sampled, top },
                                    ..
                                },
                            ..
                        },
                } if event_generation_id == generation_id => Some((sampled, top)),
                _ => None,
            })
            .unwrap();

        let (sampled, top) = log_probs;
        let top_ids: BTreeSet<u32> = top
            .iter()
            .map(|&TokenLogProbability { token_id, .. }| token_id)
            .collect();
        let probability_sum: f64 = top
            .iter()
            .map(
                |&TokenLogProbability {
                     log_probability, ..
                 }| log_probability.exp(),
            )
            .sum();

        assert_eq!(top.len(), 3);
        assert_eq!(top_ids, BTreeSet::from([0, 1, 2]));
        assert!(top_ids.contains(&sampled.token_id));
        assert!(
            (probability_sum - 1.0).abs() < 1e-12,
            "vocabulary probabilities must sum to 1.0 without unassigned padding rows, got {probability_sum}"
        );
    }

    #[test]
    fn concurrent_identical_prompts_deduplicate_kv_pages_and_admit_queued_request() {
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 10,
            kv_page_count: 10,
            max_kv_pages_per_sequence: 4,
            batch_row_capacity: 3,
            step_token_budget: 10,
            ..tiny_capacity_plan()
        };
        let backend_profile = BackendProfile {
            max_kv_pages_per_sequence: 4,
            batch_row_capacity: 3,
            step_token_budget: NonZeroU64::MIN.saturating_add(9),
            ..tiny_backend_profile()
        };
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&capacity_plan, &backend_profile),
        )
        .unwrap();

        let first_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3, 4, 5], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let queued_id = engine
            .submit_generation(greedy_request(vec![6, 7, 8], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();

        assert_eq!(
            [
                engine.occupancy().admitted_generations,
                engine.occupancy().queued_requests
            ],
            [2, 1]
        );

        let first_step_events = engine.step().unwrap().generation_events;
        assert_eq!(
            [
                engine.occupancy().admitted_generations,
                engine.occupancy().queued_requests
            ],
            [3, 0]
        );

        let mut all_events = first_step_events;
        all_events.extend(events_until_generations_end(&mut engine, 3));
        assert_eq!(
            generated_token_ids(&all_events, first_id),
            generated_token_ids(&all_events, second_id)
        );
        assert_eq!(generated_token_ids(&all_events, queued_id).len(), 1);
    }

    #[test]
    fn unaligned_prompt_saves_and_reuses_mid_step_boundary_snapshot() {
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 10,
            kv_page_count: 10,
            max_kv_pages_per_sequence: 5,
            step_token_budget: 6,
            ..tiny_capacity_plan()
        };
        let backend_profile = BackendProfile {
            max_kv_pages_per_sequence: 5,
            step_token_budget: NonZeroU64::MIN.saturating_add(5),
            ..tiny_backend_profile()
        };
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&capacity_plan, &backend_profile),
        )
        .unwrap();

        let first_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3], 3, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let first_events = events_until_generations_end(&mut engine, 1);
        let first_tokens = generated_token_ids(&first_events, first_id);
        let forwarded_after_first = engine.backend.forwarded_token_count();

        let second_id = engine
            .submit_generation(greedy_request(vec![1, 2, 3], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let second_events = events_until_generations_end(&mut engine, 1);
        assert_eq!(
            generated_token_ids(&second_events, second_id).first(),
            first_tokens.first()
        );
        assert_eq!(
            engine.backend.forwarded_token_count() - forwarded_after_first,
            1
        );
    }

    #[test]
    fn failing_token_constraint_mask_fails_only_that_generation_without_failing_batch() {
        let mut engine = InferenceEngine::<_, FailingMaskConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                tiny_backend_profile(),
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&tiny_capacity_plan(), &tiny_backend_profile()),
        )
        .unwrap();

        let failing_id = engine
            .submit_generation(GenerationRequest {
                prompt_token_ids: vec![1],
                max_generated_token_count: NonZeroUsize::MIN,
                stop_token_ids: BTreeSet::new(),
                disallowed_token_ids: Arc::new(BTreeSet::new()),
                single_use_token_ids: BTreeSet::new(),
                sampler: Box::new(GreedySampler),
                output_constraint: OutputConstraint::Constrained {
                    token_constraint: FailingMaskConstraint,
                },
                log_probability_request: LogProbabilityRequest::Omitted,
                explicit_snapshot_prefix_token_counts: Vec::new(),
            })
            .unwrap()
            .unwrap();
        let healthy_id = engine
            .submit_generation(GenerationRequest {
                prompt_token_ids: vec![2],
                max_generated_token_count: NonZeroUsize::MIN,
                stop_token_ids: BTreeSet::new(),
                disallowed_token_ids: Arc::new(BTreeSet::new()),
                single_use_token_ids: BTreeSet::new(),
                sampler: Box::new(GreedySampler),
                output_constraint: OutputConstraint::Unconstrained,
                log_probability_request: LogProbabilityRequest::Omitted,
                explicit_snapshot_prefix_token_counts: Vec::new(),
            })
            .unwrap()
            .unwrap();

        let events = engine.step().unwrap().generation_events;
        assert!(events.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Failed {
                    failure: GenerationFailure::TokenConstraint(_),
                },
            } if *generation_id == failing_id
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Finished { .. },
            } if *generation_id == healthy_id
        )));
        assert!(!engine.has_work());
    }

    #[test]
    fn backend_complete_step_failure_releases_planned_state_snapshot_storage() {
        let backend_profile = tiny_backend_profile();
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            CompleteStepFailingBackend {
                profile: backend_profile,
                vocabulary_token_ids: Arc::new(tiny_vocabulary_token_ids()),
            },
            &planned(&tiny_capacity_plan(), &backend_profile),
        )
        .unwrap();

        engine
            .submit_generation(greedy_request(vec![1, 2], 1, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let unreserved_before_step = engine.occupancy().kv_memory.unreserved_kv_pages;

        let pending = engine.begin_step().unwrap();
        assert!(matches!(
            engine.finish_step(pending),
            Err(InferenceEngineError::BackendStepFailed(_))
        ));
        assert_eq!(
            engine.occupancy().kv_memory.unreserved_kv_pages,
            unreserved_before_step
        );
    }

    #[test]
    fn speculative_decoding_commits_partial_full_zero_accept_and_mixed_non_speculative_sequences() {
        let spec = TopKTopPSpec::new(0.7, NonZeroU32::new(4).unwrap(), 0.9, 11).unwrap();
        let backend = ScriptedSpeculativeBackend::new(
            2,
            vec![
                vec![Some(sampled_tok(3))],
                vec![Some(sampled_tok(4))],
                vec![Some(sampled_tok(6))],
                vec![Some(sampled_tok(7))],
                vec![None],
                vec![Some(sampled_tok(8)), None],
                vec![None],
            ],
            vec![
                vec![sampled_output(vec![sampled_tok(2)])],
                vec![sampled_output(vec![
                    accepted_tok(3),
                    sampled_tok(5),
                    sampled_tok(9),
                ])],
                vec![sampled_output(vec![
                    accepted_tok(6),
                    accepted_tok(7),
                    sampled_tok(1),
                ])],
                vec![sampled_output(vec![sampled_tok(2)]), highest_output(3)],
                vec![
                    sampled_output(vec![sampled_tok(4), sampled_tok(9)]),
                    highest_output(5),
                ],
            ],
        );
        let plan = speculative_engine_plan();
        let mut engine =
            InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan).unwrap();

        let seq0 = engine
            .submit_generation(GenerationRequest {
                prompt_token_ids: vec![1, 2],
                max_generated_token_count: NonZeroUsize::new(9).unwrap(),
                stop_token_ids: BTreeSet::new(),
                disallowed_token_ids: Arc::default(),
                single_use_token_ids: BTreeSet::new(),
                sampler: Box::new(StubTopKTopPSampler(spec)),
                output_constraint: OutputConstraint::Unconstrained,
                log_probability_request: LogProbabilityRequest::Omitted,
                explicit_snapshot_prefix_token_counts: Vec::new(),
            })
            .unwrap()
            .unwrap();

        let step1 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step1, seq0), vec![2]);
        let step2 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step2, seq0), vec![3, 5]);
        let step3 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step3, seq0), vec![6, 7, 1]);

        let seq1 = engine
            .submit_generation(greedy_request(vec![1; 14], 2, BTreeSet::new()))
            .unwrap()
            .unwrap();
        let step4 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step4, seq0), vec![2]);
        assert_eq!(generated_token_ids(&step4, seq1), vec![3]);

        let step5 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step5, seq0), vec![4]);
        assert_eq!(generated_token_ids(&step5, seq1), vec![5]);
        assert!(step5.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Finished {
                    ending: GenerationEnding::MaxGeneratedTokenCountReached,
                },
            } if *generation_id == seq1
        )));

        let commits = &engine.into_backend().recorded_commits;
        assert_eq!(commits.len(), 3);
        assert_eq!(
            commits.first().and_then(|row| row.first()).map(
                |&SpeculativeVerificationCommit {
                     confirmed_token_count,
                     ..
                 }| confirmed_token_count
            ),
            Some(2)
        );
        assert_eq!(
            commits.get(1).and_then(|row| row.first()).map(
                |&SpeculativeVerificationCommit {
                     confirmed_token_count,
                     ..
                 }| confirmed_token_count
            ),
            Some(3)
        );
        assert_eq!(commits.get(2).map(Vec::len), Some(2));
    }

    #[test]
    fn speculative_decoding_enforces_stop_single_use_and_constraint_boundaries() {
        let backend = ScriptedSpeculativeBackend::new(
            2,
            vec![
                vec![Some(sampled_tok(4))],
                vec![Some(sampled_tok(9))],
                vec![Some(sampled_tok(2))],
                vec![Some(sampled_tok(3))],
                vec![None],
                vec![None],
                vec![Some(sampled_tok(2))],
                vec![Some(sampled_tok(2))],
                vec![Some(sampled_tok(3))],
            ],
            vec![
                vec![highest_output(2)],
                vec![sampled_output(vec![
                    accepted_tok(4),
                    accepted_tok(9),
                    sampled_tok(5),
                ])],
                vec![sampled_output(vec![sampled_tok(1)])],
                vec![sampled_output(vec![accepted_tok(2), sampled_tok(3)])],
                vec![sampled_output(vec![sampled_tok(4)])],
                vec![sampled_output(vec![sampled_tok(1)])],
                vec![empty_output()],
                vec![sampled_output(vec![sampled_tok(1)])],
                vec![sampled_output(vec![sampled_tok(2)])],
                vec![sampled_output(vec![sampled_tok(1)])],
                vec![sampled_output(vec![accepted_tok(2), sampled_tok(3)])],
            ],
        );
        let plan = speculative_engine_plan();
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();

        let seq0 = engine
            .submit_generation(GenerationRequest {
                prompt_token_ids: vec![1, 2],
                max_generated_token_count: NonZeroUsize::new(6).unwrap(),
                stop_token_ids: BTreeSet::from([9]),
                disallowed_token_ids: Arc::default(),
                single_use_token_ids: BTreeSet::from([4]),
                sampler: Box::new(GreedySampler),
                output_constraint: OutputConstraint::Unconstrained,
                log_probability_request: LogProbabilityRequest::Omitted,
                explicit_snapshot_prefix_token_counts: Vec::new(),
            })
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        let stop_events = engine.step().unwrap().generation_events;
        assert!(stop_events.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Finished {
                    ending: GenerationEnding::StopTokenGenerated { .. },
                },
            } if *generation_id == seq0
        )));

        let seq1 = engine
            .submit_generation(scripted_constrained_request(Some(3), None, 4))
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert_eq!(engine.step().unwrap().generation_events.len(), 2);
        let seq1_events = engine.step().unwrap().generation_events;
        assert!(seq1_events.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Finished {
                    ending: GenerationEnding::MaxGeneratedTokenCountReached,
                },
            } if *generation_id == seq1
        )));

        for (fail_compute, fail_consume) in [(Some(1), None), (None, Some(1)), (None, Some(2))] {
            let seq = engine
                .submit_generation(scripted_constrained_request(fail_compute, fail_consume, 4))
                .unwrap()
                .unwrap();
            assert!(!engine.step().unwrap().generation_events.is_empty());
            let events = engine.step().unwrap().generation_events;
            assert!(events.iter().any(|event| matches!(
                event,
                GenerationEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Failed {
                        failure: GenerationFailure::TokenConstraint(_),
                    },
                } if *generation_id == seq
            )));
        }
    }

    #[test]
    fn speculative_decoding_handles_verify_errors_and_empty_drafts() {
        let backend = ScriptedSpeculativeBackend::new(
            2,
            vec![vec![None], vec![Some(sampled_tok(3))], vec![None]],
            vec![
                vec![highest_output(2)],
                vec![highest_output(3)],
                vec![highest_output(2)],
                vec![sampled_output(vec![
                    SampledTokenLogit::NonFinite {
                        lowest_non_finite_token_id: 7,
                    },
                    sampled_tok(4),
                ])],
            ],
        );
        let plan = speculative_engine_plan();
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();

        let seq0 = engine
            .submit_generation(scripted_unconstrained_request(
                2,
                LogProbabilityRequest::Omitted,
            ))
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert!(
            engine
                .step()
                .unwrap()
                .generation_events
                .iter()
                .any(|event| {
                    matches!(
                        event,
                        GenerationEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Finished { .. },
                        } if *generation_id == seq0
                    )
                })
        );

        let seq1 = engine
            .submit_generation(scripted_unconstrained_request(
                4,
                LogProbabilityRequest::Omitted,
            ))
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert!(
            engine
                .step()
                .unwrap()
                .generation_events
                .iter()
                .any(|event| {
                    matches!(
                        event,
                        GenerationEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Failed {
                                failure: GenerationFailure::SpeculativeVerification(
                                    SpeculativeVerificationError::NonFiniteLogit { token_id: 7, .. }
                                ),
                            },
                        } if *generation_id == seq1
                    )
                })
        );
    }

    #[test]
    fn speculative_decoding_falls_back_when_bonus_mask_pops_only_draft_or_logprobs_requested() {
        let logprob_row = || SequenceReadoutOutput {
            vectors: vec![vec![1.0; 16]],
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        };
        let backend = ScriptedSpeculativeBackend::new(
            2,
            vec![vec![Some(sampled_tok(3))], vec![None], vec![None]],
            vec![
                vec![sampled_output(vec![sampled_tok(2)])],
                vec![sampled_output(vec![sampled_tok(3)])],
                vec![empty_output()],
                vec![logprob_row()],
                vec![logprob_row()],
            ],
        );
        let plan = speculative_engine_plan();
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();

        let seq0 = engine
            .submit_generation(scripted_constrained_request(Some(2), None, 3))
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert!(
            engine
                .step()
                .unwrap()
                .generation_events
                .iter()
                .any(|event| {
                    matches!(
                        event,
                        GenerationEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Failed {
                                failure: GenerationFailure::TokenConstraint(_),
                            },
                        } if *generation_id == seq0
                    )
                })
        );

        let seq1 = engine
            .submit_generation(scripted_unconstrained_request(
                2,
                LogProbabilityRequest::Included { top_count: 1 },
            ))
            .unwrap()
            .unwrap();
        assert!(!engine.step().unwrap().generation_events.is_empty());
        assert!(
            engine
                .step()
                .unwrap()
                .generation_events
                .iter()
                .any(|event| {
                    matches!(
                        event,
                        GenerationEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Finished { .. },
                        } if *generation_id == seq1
                    )
                })
        );
    }

    #[test]
    fn speculative_decoding_completes_constrained_and_mixed_budget_batch_mid_verify() {
        let backend = ScriptedSpeculativeBackend::new(
            2,
            vec![
                vec![Some(sampled_tok(3)), Some(sampled_tok(5))],
                vec![Some(sampled_tok(4))],
            ],
            vec![
                vec![sampled_output(vec![sampled_tok(1)]), highest_output(2)],
                vec![
                    sampled_output(vec![accepted_tok(3), accepted_tok(4), sampled_tok(6)]),
                    sampled_output(vec![accepted_tok(5), sampled_tok(7)]),
                ],
            ],
        );
        let plan = speculative_engine_plan();
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();
        let seq = engine
            .submit_generation(scripted_constrained_request(None, None, 4))
            .unwrap()
            .unwrap();
        let companion = engine
            .submit_generation(scripted_unconstrained_request(
                3,
                LogProbabilityRequest::Omitted,
            ))
            .unwrap()
            .unwrap();
        assert_eq!(engine.step().unwrap().generation_events.len(), 2);
        let ended = engine.step().unwrap().generation_events;
        for id in [seq, companion] {
            assert!(ended.iter().any(|event| matches!(
                event,
                GenerationEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Finished {
                        ending: GenerationEnding::MaxGeneratedTokenCountReached,
                    },
                } if *generation_id == id
            )));
        }
    }

    #[test]
    fn speculative_decoding_propagates_draft_and_commit_backend_errors() {
        let plan = speculative_engine_plan();
        let mut err_backend = ScriptedSpeculativeBackend::new(
            2,
            vec![],
            vec![
                vec![highest_output(2)],
                vec![highest_output(2)],
                vec![highest_output(2)],
                vec![sampled_output(vec![accepted_tok(3), sampled_tok(4)])],
            ],
        );
        err_backend.draft_responses = VecDeque::from([
            Err("d1 failure"),
            Ok(vec![Some(sampled_tok(3))]),
            Err("d2 failure"),
            Ok(vec![Some(sampled_tok(3))]),
            Ok(vec![None]),
        ]);
        err_backend.fail_commit = true;
        let mut err_engine =
            InferenceEngine::<_, ScriptedConstraint>::new(err_backend, &plan).unwrap();
        for should_cancel in [true, true, false] {
            let gen_id = err_engine
                .submit_generation(scripted_unconstrained_request(
                    4,
                    LogProbabilityRequest::Omitted,
                ))
                .unwrap()
                .unwrap();
            assert!(!err_engine.step().unwrap().generation_events.is_empty());
            assert!(matches!(
                err_engine.step(),
                Err(InferenceEngineError::BackendStepFailed(_))
            ));
            if should_cancel {
                err_engine.cancel_generation(gen_id).unwrap();
            }
        }
    }

    #[test]
    fn speculative_drafting_chunks_confirmed_passes_and_skips_defer_when_prefill_co_batched() {
        let mut plan = speculative_engine_plan();
        plan.capacity_plan.step_token_budget = 4;
        plan.backend_profile.step_token_budget = NonZeroU64::MIN.saturating_add(3);
        let mut backend = ScriptedSpeculativeBackend::new(
            2,
            vec![
                vec![Some(sampled_tok(3)), None],
                vec![Some(sampled_tok(4))],
                vec![None, None],
                vec![None],
                vec![None],
            ],
            vec![
                vec![highest_output(2), highest_output(2)],
                vec![
                    sampled_output(vec![accepted_tok(3), accepted_tok(4), sampled_tok(5)]),
                    highest_output(6),
                ],
                vec![highest_output(2), highest_output(2), highest_output(2)],
            ],
        );
        backend.profile.step_token_budget = NonZeroU64::MIN.saturating_add(3);
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();
        let _: GenerationId = engine
            .submit_generation(scripted_unconstrained_request(
                8,
                LogProbabilityRequest::Omitted,
            ))
            .unwrap()
            .unwrap();
        let _: GenerationId = engine
            .submit_generation(scripted_unconstrained_request(
                8,
                LogProbabilityRequest::Omitted,
            ))
            .unwrap()
            .unwrap();
        assert_eq!(engine.step().unwrap().generation_events.len(), 2);
        assert_eq!(engine.step().unwrap().generation_events.len(), 4);

        let mut one_tok = scripted_unconstrained_request(4, LogProbabilityRequest::Omitted);
        one_tok.prompt_token_ids = vec![1];
        let _: GenerationId = engine.submit_generation(one_tok).unwrap().unwrap();
        let step3_events = engine.step().unwrap().generation_events;
        assert_eq!(step3_events.len(), 3);
        let req_a = MtpDraftSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_mtp_position: 0,
            token_ids: vec![1, 2, 3],
            commits_mtp_state: true,
            reset_speculative_tail_from_committed: false,
            draft_readout: None,
        };
        let req_b = MtpDraftSequence {
            sequence_slot: 1,
            token_ids: vec![4, 5],
            ..req_a.clone()
        };
        let chunked_out = engine
            .run_budgeted_mtp_draft_requests(&[req_a, req_b])
            .unwrap();
        assert_eq!(chunked_out.len(), 2);
    }

    #[test]
    fn speculative_kv_page_preallocation_expands_budget_and_skips_without_preempting_when_full() {
        let profile = speculative_backend_profile();
        let capacity_plan = CapacityPlan {
            device_memory_budget_bytes: 32,
            kv_page_count: 5,
            step_token_budget: 64,
            batch_row_capacity: 4,
            max_kv_pages_per_sequence: 8,
            served_context_tokens: 64,
            ..tiny_capacity_plan()
        };
        let plan = planned(&capacity_plan, &profile);
        let backend = ScriptedSpeculativeBackend::new(
            3,
            vec![
                vec![Some(sampled_tok(3)), Some(sampled_tok(4))],
                vec![Some(sampled_tok(5))],
                vec![Some(sampled_tok(6))],
            ],
            vec![
                vec![highest_output(2), highest_output(2)],
                vec![
                    sampled_output(vec![
                        accepted_tok(3),
                        accepted_tok(5),
                        accepted_tok(6),
                        sampled_tok(7),
                    ]),
                    sampled_output(vec![accepted_tok(4), sampled_tok(8)]),
                ],
            ],
        );
        let mut engine = InferenceEngine::<_, ScriptedConstraint>::new(backend, &plan).unwrap();
        let mut prompt_6 = scripted_unconstrained_request(6, LogProbabilityRequest::Omitted);
        prompt_6.prompt_token_ids = vec![1, 2, 3, 4, 5, 6];
        let _: GenerationId = engine.submit_generation(prompt_6).unwrap().unwrap();
        let mut second_6 = scripted_unconstrained_request(6, LogProbabilityRequest::Omitted);
        second_6.prompt_token_ids = vec![1, 2, 3, 4, 5, 7];
        let _: GenerationId = engine.submit_generation(second_6).unwrap().unwrap();
        assert_eq!(engine.step().unwrap().generation_events.len(), 2);
        let step2_events = engine.step().unwrap().generation_events;
        assert_eq!(step2_events.len(), 6);
    }

    #[test]
    fn speculative_drafting_uses_gpu_chain_for_uniform_unconstrained_and_truncates_on_stop_token() {
        let mut backend = ScriptedSpeculativeBackend::new(
            3,
            Vec::new(),
            vec![
                vec![highest_output(2), highest_output(2)],
                vec![
                    sampled_output(vec![accepted_tok(3), accepted_tok(9), sampled_tok(1)]),
                    sampled_output(vec![
                        accepted_tok(4),
                        accepted_tok(5),
                        accepted_tok(6),
                        sampled_tok(7),
                    ]),
                ],
            ],
        );
        backend.chain_responses = VecDeque::from([
            Ok(Some(MtpDraftChainOutput {
                per_sequence_drafts: vec![
                    vec![
                        Some(sampled_tok(3)),
                        Some(sampled_tok(9)),
                        Some(sampled_tok(8)),
                    ],
                    vec![
                        Some(sampled_tok(4)),
                        Some(sampled_tok(5)),
                        Some(sampled_tok(6)),
                    ],
                ],
            })),
            Err("simulated chain failure"),
        ]);
        let plan = speculative_engine_plan();
        let mut engine =
            InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan).unwrap();
        let seq0 = engine
            .submit_generation(greedy_request(vec![1, 2], 6, BTreeSet::from([9])))
            .unwrap()
            .unwrap();
        let mut req1 = greedy_request(vec![1, 2], 10, BTreeSet::new());
        req1.single_use_token_ids = BTreeSet::from([4]);
        let seq1 = engine.submit_generation(req1).unwrap().unwrap();

        assert_eq!(engine.step().unwrap().generation_events.len(), 2);
        let step2 = engine.step().unwrap().generation_events;
        assert_eq!(generated_token_ids(&step2, seq0), vec![3]);
        assert_eq!(generated_token_ids(&step2, seq1), vec![4, 5, 6, 7]);
        assert!(step2.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Finished {
                    ending: GenerationEnding::StopTokenGenerated {
                        stop_token: GeneratedToken { token_id: 9, .. },
                    },
                },
            } if *generation_id == seq0
        )));
        assert!(matches!(
            engine.step(),
            Err(InferenceEngineError::BackendStepFailed(_))
        ));
    }

    #[test]
    fn selected_logits_request_matches_full_logits_and_reuses_explicit_shared_checkpoints() {
        let backend_profile = tiny_backend_profile();
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.kv_page_count = 32;
        capacity_plan.max_kv_pages_per_sequence = 8;
        capacity_plan.served_context_tokens = 32;
        let plan = planned(&capacity_plan, &backend_profile);
        let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
            ReferenceBackend::new(
                SyntheticReferenceTransformer::load_tiny_hybrid()
                    .unwrap()
                    .transformer,
                backend_profile,
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &plan,
        )
        .unwrap();

        let prompt_a = vec![0, 1, 2, 3, 1, 2, 3, 0, 2, 1];
        let subset: Arc<[u32]> = Arc::from([3_u32, 0_u32, 2_u32]);
        let mut selected_req = greedy_request(prompt_a.clone(), 1, BTreeSet::new());
        selected_req.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::clone(&subset),
        };
        selected_req.explicit_snapshot_prefix_token_counts = vec![4, 8];
        let selected_id = engine.submit_generation(selected_req).unwrap().unwrap();
        let selected_events = events_until_generations_end(&mut engine, 1);
        let selected_logits = selected_events
            .iter()
            .find_map(|event| match event {
                GenerationEvent::TokenGenerated {
                    generation_id,
                    output_token,
                } if *generation_id == selected_id => {
                    if let GeneratedTokenLogProbabilities::SelectedLogits { logits } =
                        &output_token.generated_token.log_probabilities
                    {
                        Some(logits.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(selected_logits.len(), subset.len());

        let mut full_req = greedy_request(prompt_a, 1, BTreeSet::new());
        full_req.log_probability_request = LogProbabilityRequest::Included { top_count: 4 };
        let full_id = engine.submit_generation(full_req).unwrap().unwrap();
        let forwarded_before_warm = engine.backend.forwarded_token_count();
        let full_events = events_until_generations_end(&mut engine, 1);
        assert_eq!(
            engine
                .backend
                .forwarded_token_count()
                .saturating_sub(forwarded_before_warm),
            2
        );
        let full_top = full_events
            .iter()
            .find_map(|event| match event {
                GenerationEvent::TokenGenerated {
                    generation_id,
                    output_token,
                } if *generation_id == full_id => {
                    match &output_token.generated_token.log_probabilities {
                        GeneratedTokenLogProbabilities::Included { top, .. } => Some(top.clone()),
                        GeneratedTokenLogProbabilities::Omitted
                        | GeneratedTokenLogProbabilities::SelectedLogits { .. } => None,
                    }
                }
                _ => None,
            })
            .unwrap();
        let selected_max = selected_logits
            .iter()
            .map(|&TokenLogit { logit, .. }| logit)
            .fold(f64::NEG_INFINITY, f64::max);
        let top_token = full_top.first().unwrap().token_id;
        if let Some(matched) = selected_logits
            .iter()
            .find(|&&TokenLogit { token_id, .. }| token_id == top_token)
        {
            assert!((matched.logit - selected_max).abs() < 1e-9);
        }

        let mut branch_req = greedy_request(vec![0, 1, 2, 3, 0, 0, 0, 0, 1], 1, BTreeSet::new());
        branch_req.log_probability_request =
            LogProbabilityRequest::SelectedLogits { token_ids: subset };
        let _: GenerationId = engine.submit_generation(branch_req).unwrap().unwrap();
        let before_branch = engine.backend.forwarded_token_count();
        assert!(!events_until_generations_end(&mut engine, 1).is_empty());
        assert_eq!(
            engine
                .backend
                .forwarded_token_count()
                .saturating_sub(before_branch),
            5
        );
    }

    #[test]
    fn duty_cycled_decode_window_defers_decision_prefill_and_reports_split_occupancy() {
        let mut capacity_plan = tiny_capacity_plan();
        capacity_plan.batch_row_capacity = 3;
        capacity_plan.kv_page_count = 32;
        capacity_plan.max_kv_pages_per_sequence = 8;
        capacity_plan.step_token_budget = 8;
        capacity_plan.served_context_tokens = 16;
        let mut profile = tiny_backend_profile();
        profile.batch_row_capacity = 3;
        profile.max_kv_pages_per_sequence = 8;
        profile.step_token_budget = NonZeroU64::new(8).unwrap();
        let plan = planned(&capacity_plan, &profile).with_decision_scheduling_policy(
            DecisionSchedulingPolicy {
                prefill_deferral_policy: DecisionPrefillDeferralPolicy {
                    completion_decode_window_steps: 2,
                },
                max_mixed_load_decision_slots: NonZeroUsize::new(1),
            },
        );
        let backend = ReferenceBackend::new(
            SyntheticReferenceTransformer::load_tiny_hybrid()
                .unwrap()
                .transformer,
            profile,
            Arc::new(tiny_vocabulary_token_ids()),
        )
        .unwrap();
        let mut engine =
            InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan).unwrap();

        let completion_id = engine
            .submit_generation(greedy_request(vec![0, 1], 5, BTreeSet::new()))
            .unwrap()
            .unwrap();
        drop(engine.step().unwrap());

        let mut d1 = greedy_request(vec![0, 1, 2, 3], 1, BTreeSet::new());
        d1.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::from([0_u32, 1]),
        };
        let mut d2 = greedy_request(vec![0, 1, 2, 4], 1, BTreeSet::new());
        d2.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::from([0_u32, 1]),
        };
        let d1_id = engine.submit_generation(d1).unwrap().unwrap();
        let _d2_id = engine.submit_generation(d2).unwrap().unwrap();

        let occupancy = engine.occupancy();
        assert_eq!(occupancy.admitted_completion_generations, 1);
        assert_eq!(occupancy.admitted_decision_generations, 1);
        assert_eq!(occupancy.queued_completion_requests, 0);
        assert_eq!(occupancy.queued_decision_requests, 1);

        let before_window = engine.backend.forwarded_token_count();
        let step1 = engine.step().unwrap();
        assert!(step1.generation_events.iter().all(|event| !matches!(
            event,
            GenerationEvent::Ended { generation_id, .. } if *generation_id == d1_id
        )));
        assert_eq!(
            engine
                .backend
                .forwarded_token_count()
                .saturating_sub(before_window),
            1
        );

        let before_step2 = engine.backend.forwarded_token_count();
        let step2 = engine.step().unwrap();
        assert!(step2.generation_events.iter().all(|event| !matches!(
            event,
            GenerationEvent::Ended { generation_id, .. } if *generation_id == d1_id
        )));
        assert_eq!(
            engine
                .backend
                .forwarded_token_count()
                .saturating_sub(before_step2),
            1
        );

        let step3 = engine.step().unwrap();
        assert!(step3.generation_events.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended { generation_id, .. } if *generation_id == d1_id
        )));

        let remaining = events_until_generations_end(&mut engine, 2);
        assert!(remaining.iter().any(|event| matches!(
            event,
            GenerationEvent::Ended { generation_id, .. } if *generation_id == completion_id
        )));
    }

    #[test]
    fn invalid_selected_logits_requests_are_rejected_at_submission() {
        let plan = speculative_engine_plan();
        let mut backend = ScriptedSpeculativeBackend::new(0, Vec::new(), Vec::new());
        backend.max_selected_logit_columns = 2;
        let mut engine =
            InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan).unwrap();

        let mut empty_req = greedy_request(vec![0, 1], 1, BTreeSet::new());
        empty_req.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::from([]),
        };
        assert!(matches!(
            engine.submit_generation(empty_req).unwrap(),
            Err(InferenceEngineError::EmptySelectedLogitTokenIds)
        ));

        let mut too_many_req = greedy_request(vec![0, 1], 1, BTreeSet::new());
        too_many_req.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::from([0_u32, 1, 2]),
        };
        assert!(matches!(
            engine.submit_generation(too_many_req).unwrap(),
            Err(
                InferenceEngineError::SelectedLogitTokenCountExceedsBackendLimit {
                    requested_count: 3,
                    max_count: 2,
                }
            )
        ));

        let mut oov_req = greedy_request(vec![0, 1], 1, BTreeSet::new());
        oov_req.log_probability_request = LogProbabilityRequest::SelectedLogits {
            token_ids: Arc::from([0_u32, 99]),
        };
        assert!(matches!(
            engine.submit_generation(oov_req).unwrap(),
            Err(InferenceEngineError::PromptTokenIdOutsideEmbedding {
                token_id: 99,
                embedding_row_count: 16,
            })
        ));
    }
}
