use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;
use std::mem;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_admission_controller::admission_workload_class::AdmissionWorkloadClass;
use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::mtp_draft_readout::MtpDraftReadout;
use mist_backend::mtp_draft_sequence::MtpDraftSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory::SequenceMemory;
use mist_step_scheduler::sequence_scheduling_class::SequenceSchedulingClass;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::logits_with_log_normalizer::LogitsWithLogNormalizer;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampler_logit_readout::SamplerLogitReadout;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;

use crate::admitted_sequence_memory::AdmittedSequenceMemory;
use crate::admitted_sequence_memory_step::AdmittedSequenceMemoryStep;
use crate::generated_token::GeneratedToken;
use crate::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
use crate::generation_ending::GenerationEnding;
use crate::generation_event::GenerationEvent;
use crate::generation_failure::GenerationFailure;
use crate::generation_id::GenerationId;
use crate::generation_outcome::GenerationOutcome;
use crate::generation_request::GenerationRequest;
use crate::inference_engine_error::InferenceEngineError;
use crate::log_probability_request::LogProbabilityRequest;
use crate::model_logits::ModelLogits;
use crate::output_constraint::OutputConstraint;
use crate::output_token::OutputToken;
use crate::pending_sequence::PendingSequence;
use crate::planned_state_snapshot::PlannedStateSnapshot;
use crate::preempted_generation::PreemptedGeneration;
use crate::preempted_sequence::PreemptedSequence;
use crate::releasable_sequence_memory::ReleasableSequenceMemory;
use crate::resolved_speculative_outcome::ResolvedSpeculativeOutcome;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_draft_state::SequenceDraftState;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_output::SequenceStepOutput;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::token_generation::TokenGeneration;
use crate::token_sampling_outcome::TokenSamplingOutcome;

pub struct AdmittedGeneration<TTokenConstraint: TokenConstraint> {
    pub generation_id: GenerationId,
    admitted_sequence_memory: AdmittedSequenceMemory,
    known_token_ids: Vec<u32>,
    prompt_token_count: usize,
    max_generated_token_count: NonZeroUsize,
    stop_token_ids: BTreeSet<u32>,
    disallowed_token_ids: Arc<BTreeSet<u32>>,
    single_use_token_ids: BTreeSet<u32>,
    sampler: Box<dyn TokenSampler + Send>,
    output_constraint: OutputConstraint<TTokenConstraint>,
    log_probability_request: LogProbabilityRequest,
    explicit_snapshot_prefix_token_counts: Vec<usize>,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    reported_grammar_capture_count: usize,
    pending_constraint_error: Option<TTokenConstraint::Error>,
    pending_mtp_confirmed_tokens: Vec<u32>,
}

impl<TTokenConstraint: TokenConstraint> AdmittedGeneration<TTokenConstraint> {
    pub fn from_preempted(
        PreemptedGeneration {
            generation_id,
            known_token_ids,
            prompt_token_count,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids,
            single_use_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
            explicit_snapshot_prefix_token_counts,
            vocabulary_token_ids,
            reported_grammar_capture_count,
        }: PreemptedGeneration<TTokenConstraint>,
        sequence_memory: SequenceMemory,
    ) -> Self {
        Self {
            generation_id,
            admitted_sequence_memory: AdmittedSequenceMemory::new(sequence_memory),
            known_token_ids,
            prompt_token_count,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids,
            single_use_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
            explicit_snapshot_prefix_token_counts,
            vocabulary_token_ids,
            reported_grammar_capture_count,
            pending_constraint_error: None,
            pending_mtp_confirmed_tokens: Vec::new(),
        }
    }

    pub fn new(
        generation_id: GenerationId,
        GenerationRequest {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids,
            single_use_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
            explicit_snapshot_prefix_token_counts,
        }: GenerationRequest<TTokenConstraint>,
        sequence_memory: SequenceMemory,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Self {
        Self {
            generation_id,
            admitted_sequence_memory: AdmittedSequenceMemory::new(sequence_memory),
            prompt_token_count: prompt_token_ids.len(),
            known_token_ids: prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids,
            single_use_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
            explicit_snapshot_prefix_token_counts,
            vocabulary_token_ids,
            reported_grammar_capture_count: 0,
            pending_constraint_error: None,
            pending_mtp_confirmed_tokens: Vec::new(),
        }
    }

    pub fn advance<TBackendError: Error + 'static>(
        mut self,
        SequenceStepOutput {
            commit:
                SequenceStepCommit {
                    next_cached_token_count,
                    next_token_position,
                    planned_state_snapshots,
                    ..
                },
            readout_output,
            speculative_outcome,
            ..
        }: SequenceStepOutput,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        generation_events: &mut Vec<GenerationEvent<TTokenConstraint::Error>>,
        released_duplicate_kv_pages: &mut bool,
    ) -> Result<SequenceAdvance<Self>, InferenceEngineError<TBackendError>> {
        if let Some(speculative_outcome) = speculative_outcome {
            return self.advance_speculative(
                speculative_outcome,
                kv_memory,
                tokens_per_kv_page,
                generation_events,
                released_duplicate_kv_pages,
            );
        }

        self.admitted_sequence_memory
            .advance(
                next_cached_token_count,
                &self.known_token_ids,
                self.known_token_ids.len(),
                planned_state_snapshots,
                kv_memory,
                tokens_per_kv_page,
            )
            .map(|released_any| {
                *released_duplicate_kv_pages |= released_any;

                self.advance_with_readout_output(
                    next_token_position,
                    readout_output,
                    generation_events,
                )
            })
    }

    pub const fn allocated_kv_page_count(&self) -> usize {
        self.admitted_sequence_memory.allocated_kv_page_count()
    }

    pub fn append_kv_page(&mut self, kv_page: u32) {
        self.admitted_sequence_memory.append_kv_page(kv_page);
    }

    pub fn build_committed_mtp_draft_request(
        &mut self,
        draft_readout: Option<MtpDraftReadout>,
    ) -> MtpDraftSequence {
        let token_ids = mem::take(&mut self.pending_mtp_confirmed_tokens);
        let first_mtp_pos = self
            .admitted_sequence_memory
            .cached_token_count()
            .saturating_sub(token_ids.len());
        let first_mtp_position = u32::try_from(first_mtp_pos).unwrap_or(0);
        MtpDraftSequence {
            sequence_slot: self.admitted_sequence_memory.sequence_slot(),
            pages_source: self.admitted_sequence_memory.pages_source(),
            first_mtp_position,
            token_ids,
            commits_mtp_state: true,
            reset_speculative_tail_from_committed: false,
            draft_readout,
        }
    }

    pub fn build_speculative_draft_state(
        &self,
        sequence_index: usize,
        draft_budget: usize,
        sampling_mode: RowSamplingMode,
    ) -> SequenceDraftState<TTokenConstraint> {
        let base_cached_tokens =
            u32::try_from(self.admitted_sequence_memory.cached_token_count()).unwrap_or(0);
        let constraint = match &self.output_constraint {
            OutputConstraint::Unconstrained => OutputConstraint::Unconstrained,
            OutputConstraint::Constrained { token_constraint } => OutputConstraint::Constrained {
                token_constraint: token_constraint.independent_copy(),
            },
        };
        SequenceDraftState {
            sequence_index,
            sequence_slot: self.admitted_sequence_memory.sequence_slot(),
            pages_source: self.admitted_sequence_memory.pages_source(),
            base_cached_tokens,
            sampling_mode,
            stop_token_ids: self.stop_token_ids.clone(),
            constraint,
            disallowed_token_ids: Arc::clone(&self.disallowed_token_ids),
            single_use_token_ids: self.single_use_token_ids.clone(),
            draft_budget,
            draft_token_ids: Vec::with_capacity(draft_budget),
            row_allowed_token_masks: Vec::with_capacity(draft_budget),
            row_disallowed_token_ids: Vec::with_capacity(draft_budget),
            pending_readout: None,
            stopped_drafting: false,
            stopped_on_constraint_error: false,
        }
    }

    pub fn gpu_speculative_sampling_mode(&self) -> Option<RowSamplingMode> {
        self.pending_constraint_error
            .is_none()
            .then(|| self.gpu_sampling_mode())
            .flatten()
    }

    pub const fn has_pending_mtp_confirmed_tokens(&self) -> bool {
        !self.pending_mtp_confirmed_tokens.is_empty()
    }

    pub fn into_preempted(self) -> PreemptedSequence<TTokenConstraint> {
        let current_token_count = self.known_token_ids.len();
        let releasable_memory = self.admitted_sequence_memory.end();

        PreemptedSequence {
            pending_sequence: PendingSequence::Preempted(PreemptedGeneration {
                generation_id: self.generation_id,
                known_token_ids: self.known_token_ids,
                prompt_token_count: self.prompt_token_count,
                max_generated_token_count: self.max_generated_token_count,
                stop_token_ids: self.stop_token_ids,
                disallowed_token_ids: self.disallowed_token_ids,
                single_use_token_ids: self.single_use_token_ids,
                sampler: self.sampler,
                output_constraint: self.output_constraint,
                log_probability_request: self.log_probability_request,
                explicit_snapshot_prefix_token_counts: self.explicit_snapshot_prefix_token_counts,
                vocabulary_token_ids: self.vocabulary_token_ids,
                reported_grammar_capture_count: self.reported_grammar_capture_count,
            }),
            releasable_memory,
            current_token_count,
        }
    }

    pub fn into_releasable_sequence_memory(self) -> ReleasableSequenceMemory {
        self.admitted_sequence_memory.end()
    }

    pub const fn is_decision(&self) -> bool {
        self.log_probability_request.is_selected_logits()
    }

    pub fn plan_speculative_verify_step<TBackendError: Error + 'static>(
        &self,
        draft_token_ids: Vec<u32>,
        verify_rows: Vec<SpeculativeVerifyRow>,
    ) -> Result<SequenceStepPlan, InferenceEngineError<TBackendError>> {
        let confirmed_token_id = self
            .known_token_ids
            .get(self.admitted_sequence_memory.cached_token_count())
            .copied()
            .unwrap_or(0);
        self.admitted_sequence_memory.plan_speculative_verify_step(
            confirmed_token_id,
            draft_token_ids,
            verify_rows,
        )
    }

    pub fn plan_step<TBackendError: Error + 'static>(
        &mut self,
        token_count: usize,
        tokens_per_kv_page: NonZeroUsize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
        in_progress_snapshots: &mut Vec<PlannedStateSnapshot>,
    ) -> Result<SequenceStepPlan, InferenceEngineError<TBackendError>> {
        let token_span = self.admitted_sequence_memory.step_token_span(token_count);
        let prompt_last_full_page_tokens =
            (self.prompt_token_count / tokens_per_kv_page).saturating_mul(tokens_per_kv_page.get());
        let needs_readout = token_span.next_cached_token_count == self.known_token_ids.len();
        let known_token_ids = &self.known_token_ids;
        let memory = &self.admitted_sequence_memory;
        let sampler = &*self.sampler;
        let log_probability_request = &self.log_probability_request;
        let explicit_snapshot_prefix_token_counts = &self.explicit_snapshot_prefix_token_counts;
        let disallowed_token_ids = &self.disallowed_token_ids;
        let output_constraint = &mut self.output_constraint;
        let pending_constraint_error = &mut self.pending_constraint_error;

        memory.plan_step(
            known_token_ids,
            AdmittedSequenceMemoryStep {
                token_span,
                prompt_last_full_page_tokens,
                explicit_snapshot_prefix_token_counts,
                fork_snapshot_saves: Vec::new(),
                in_progress_snapshots,
            },
            |next_position| {
                if needs_readout {
                    Self::plan_sampling_readout(
                        sampler,
                        log_probability_request,
                        disallowed_token_ids,
                        output_constraint,
                        pending_constraint_error,
                        next_position,
                    )
                } else {
                    SequenceReadout::Nothing
                }
            },
            tokens_per_kv_page,
            state_snapshot_interval_tokens,
            kv_memory,
        )
    }

    pub const fn remaining_speculative_draft_capacity(&self) -> usize {
        self.max_generated_token_count
            .get()
            .saturating_sub(self.generated_token_count())
            .saturating_sub(1)
    }

    pub const fn required_kv_page_count_after(
        &self,
        token_count: usize,
        tokens_per_kv_page: NonZeroUsize,
    ) -> usize {
        self.admitted_sequence_memory
            .step_token_span(token_count)
            .next_cached_token_count
            .div_ceil(tokens_per_kv_page.get())
    }

    pub fn speculative_draft_budget(
        &self,
        max_draft: u32,
        tokens_per_kv_page: NonZeroUsize,
    ) -> usize {
        let cached = self.admitted_sequence_memory.cached_token_count();
        let gen_limit = self.remaining_speculative_draft_capacity();
        let page_capacity_tokens = self
            .admitted_sequence_memory
            .allocated_kv_page_count()
            .saturating_mul(tokens_per_kv_page.get());
        let page_limit = page_capacity_tokens.saturating_sub(cached.saturating_add(1));
        (max_draft as usize).min(gen_limit).min(page_limit)
    }

    pub const fn token_counts(&self) -> SequenceTokenCounts {
        SequenceTokenCounts {
            prompt: self.prompt_token_count,
            known: self.known_token_ids.len(),
            cached: self.admitted_sequence_memory.cached_token_count(),
            scheduling_class: if self.is_decision() {
                SequenceSchedulingClass::Decision
            } else {
                SequenceSchedulingClass::Completion
            },
        }
    }

    pub const fn workload_class(&self) -> AdmissionWorkloadClass {
        if self.is_decision() {
            AdmissionWorkloadClass::Decision
        } else {
            AdmissionWorkloadClass::Completion
        }
    }

    fn advance_speculative<TBackendError: Error + 'static>(
        mut self,
        speculative_outcome: ResolvedSpeculativeOutcome,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        generation_events: &mut Vec<GenerationEvent<TTokenConstraint::Error>>,
        released_duplicate_kv_pages: &mut bool,
    ) -> Result<SequenceAdvance<Self>, InferenceEngineError<TBackendError>> {
        let generation_id = self.generation_id;
        let outcome = match speculative_outcome {
            ResolvedSpeculativeOutcome::Verified(outcome) => outcome,
            ResolvedSpeculativeOutcome::Failed(error) => {
                generation_events.push(GenerationEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Failed {
                        failure: GenerationFailure::SpeculativeVerification(error),
                    },
                });
                return Ok(SequenceAdvance::Ended(self.admitted_sequence_memory.end()));
            }
        };

        let confirmed_count = outcome.accepted_draft_count.saturating_add(1);
        let next_cached = self
            .admitted_sequence_memory
            .cached_token_count()
            .saturating_add(confirmed_count);

        let mut emitted_ids = Vec::with_capacity(outcome.emitted_tokens.len());
        let mut ended = false;
        for token_logit in outcome.emitted_tokens {
            let generated_token = GeneratedToken {
                token_id: token_logit.token_id,
                log_probabilities: GeneratedTokenLogProbabilities::Omitted,
            };
            match self.apply_generated_token(generated_token) {
                TokenSamplingOutcome::Failed(failure) => {
                    generation_events.push(GenerationEvent::Ended {
                        generation_id,
                        outcome: GenerationOutcome::Failed { failure },
                    });
                    ended = true;
                    break;
                }
                TokenSamplingOutcome::Sampled {
                    token_generation: TokenGeneration::Stop { stop_token },
                } => {
                    generation_events.push(GenerationEvent::Ended {
                        generation_id,
                        outcome: GenerationOutcome::Finished {
                            ending: GenerationEnding::StopTokenGenerated { stop_token },
                        },
                    });
                    ended = true;
                    break;
                }
                TokenSamplingOutcome::Sampled {
                    token_generation: TokenGeneration::Output(output_token),
                } => {
                    let token_id = output_token.generated_token.token_id;
                    self.known_token_ids.push(token_id);
                    emitted_ids.push(token_id);
                    self.reported_grammar_capture_count = self
                        .reported_grammar_capture_count
                        .saturating_add(output_token.completed_grammar_captures.len());
                    generation_events.push(GenerationEvent::TokenGenerated {
                        generation_id,
                        output_token,
                    });
                    if self.generated_token_count() >= self.max_generated_token_count.get() {
                        generation_events.push(GenerationEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Finished {
                                ending: GenerationEnding::MaxGeneratedTokenCountReached,
                            },
                        });
                        ended = true;
                        break;
                    }
                }
            }
        }

        if ended {
            Ok(SequenceAdvance::Ended(self.admitted_sequence_memory.end()))
        } else {
            self.pending_mtp_confirmed_tokens = emitted_ids;
            self.admitted_sequence_memory
                .advance(
                    next_cached,
                    &self.known_token_ids,
                    next_cached,
                    Vec::new(),
                    kv_memory,
                    tokens_per_kv_page,
                )
                .map(|released_any| {
                    *released_duplicate_kv_pages |= released_any;
                    SequenceAdvance::Continuing(self)
                })
        }
    }

    fn advance_with_readout_output(
        mut self,
        next_token_position: u32,
        SequenceReadoutOutput {
            vectors,
            highest_vocabulary_logits,
            sampled_token_logits,
            selected_token_logit_rows,
        }: SequenceReadoutOutput,
        generation_events: &mut Vec<GenerationEvent<TTokenConstraint::Error>>,
    ) -> SequenceAdvance<Self> {
        let generation_id = self.generation_id;

        if let Some(error) = self.pending_constraint_error.take() {
            generation_events.push(GenerationEvent::Ended {
                generation_id,
                outcome: GenerationOutcome::Failed {
                    failure: GenerationFailure::TokenConstraint(error),
                },
            });

            return SequenceAdvance::Ended(self.admitted_sequence_memory.end());
        }

        let Ok([model_logits]) = <[Result<ModelLogits, FiniteLogitsError>; 1]>::try_from(
            vectors
                .into_iter()
                .map(|vector| FiniteLogits::new(vector).map(ModelLogits::FullLogitRow))
                .chain(highest_vocabulary_logits.into_iter().map(|highest_logit| {
                    highest_logit
                        .into_finite_logits()
                        .map(ModelLogits::HighestVocabularyLogit)
                }))
                .chain(sampled_token_logits.into_iter().map(|sampled_logit| {
                    sampled_logit
                        .into_finite_logits()
                        .map(ModelLogits::SampledToken)
                }))
                .chain(
                    selected_token_logit_rows
                        .into_iter()
                        .map(|selected_logits| {
                            HighestLogit::of_selected_logits(&selected_logits).map(|best| {
                                ModelLogits::SelectedTokens {
                                    best,
                                    logits: selected_logits,
                                }
                            })
                        }),
                )
                .collect::<Vec<Result<ModelLogits, FiniteLogitsError>>>(),
        ) else {
            return SequenceAdvance::Continuing(self);
        };

        let sampling_outcome = match model_logits {
            Ok(model_logits) => self.sample_next_token(&model_logits, next_token_position),
            Err(error) => TokenSamplingOutcome::Failed(GenerationFailure::Sampling(error)),
        };

        match sampling_outcome {
            TokenSamplingOutcome::Failed(failure) => {
                generation_events.push(GenerationEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Failed { failure },
                });

                SequenceAdvance::Ended(self.admitted_sequence_memory.end())
            }
            TokenSamplingOutcome::Sampled {
                token_generation: TokenGeneration::Stop { stop_token },
            } => {
                generation_events.push(GenerationEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Finished {
                        ending: GenerationEnding::StopTokenGenerated { stop_token },
                    },
                });

                SequenceAdvance::Ended(self.admitted_sequence_memory.end())
            }
            TokenSamplingOutcome::Sampled {
                token_generation: TokenGeneration::Output(output_token),
            } => {
                let token_id = output_token.generated_token.token_id;
                self.known_token_ids.push(token_id);
                self.pending_mtp_confirmed_tokens = vec![token_id];
                self.reported_grammar_capture_count = self
                    .reported_grammar_capture_count
                    .saturating_add(output_token.completed_grammar_captures.len());
                generation_events.push(GenerationEvent::TokenGenerated {
                    generation_id,
                    output_token,
                });

                if self.generated_token_count() >= self.max_generated_token_count.get() {
                    generation_events.push(GenerationEvent::Ended {
                        generation_id,
                        outcome: GenerationOutcome::Finished {
                            ending: GenerationEnding::MaxGeneratedTokenCountReached,
                        },
                    });

                    SequenceAdvance::Ended(self.admitted_sequence_memory.end())
                } else {
                    SequenceAdvance::Continuing(self)
                }
            }
        }
    }

    fn apply_generated_token(
        &mut self,
        generated_token: GeneratedToken,
    ) -> TokenSamplingOutcome<TTokenConstraint::Error> {
        if self.stop_token_ids.contains(&generated_token.token_id) {
            return TokenSamplingOutcome::Sampled {
                token_generation: TokenGeneration::Stop {
                    stop_token: generated_token,
                },
            };
        }

        if self.single_use_token_ids.remove(&generated_token.token_id) {
            Arc::make_mut(&mut self.disallowed_token_ids).insert(generated_token.token_id);
        }

        match &mut self.output_constraint {
            OutputConstraint::Constrained { token_constraint } => token_constraint
                .consume_token_id(generated_token.token_id)
                .map(|()| {
                    TokenGeneration::Output(OutputToken {
                        generated_token,
                        completed_grammar_captures: token_constraint
                            .captures_after(self.reported_grammar_capture_count),
                    })
                })
                .map_err(GenerationFailure::TokenConstraint),
            OutputConstraint::Unconstrained => Ok(TokenGeneration::Output(OutputToken {
                generated_token,
                completed_grammar_captures: Vec::new(),
            })),
        }
        .map_or_else(TokenSamplingOutcome::Failed, |token_generation| {
            TokenSamplingOutcome::Sampled { token_generation }
        })
    }

    const fn generated_token_count(&self) -> usize {
        self.known_token_ids
            .len()
            .saturating_sub(self.prompt_token_count)
    }

    fn gpu_sampling_mode(&self) -> Option<RowSamplingMode> {
        match (self.sampler.logit_readout(), &self.log_probability_request) {
            (SamplerLogitReadout::HighestAllowedLogit, LogProbabilityRequest::Omitted) => {
                Some(RowSamplingMode::Greedy)
            }
            (SamplerLogitReadout::TopKTopPSampled(spec), LogProbabilityRequest::Omitted) => {
                Some(RowSamplingMode::TopKTopP(spec))
            }
            _ => None,
        }
    }

    fn log_probabilities_of(
        &self,
        model_logits: &FiniteLogits,
        sampled_token_logit: TokenLogit,
    ) -> GeneratedTokenLogProbabilities {
        if let LogProbabilityRequest::Included { top_count } = self.log_probability_request {
            let logits_with_log_normalizer = LogitsWithLogNormalizer::new(model_logits);

            GeneratedTokenLogProbabilities::Included {
                sampled: logits_with_log_normalizer.log_probability(sampled_token_logit),
                top: logits_with_log_normalizer.top_log_probabilities(top_count),
            }
        } else {
            GeneratedTokenLogProbabilities::Omitted
        }
    }

    fn plan_sampling_readout(
        sampler: &(dyn TokenSampler + Send),
        log_probability_request: &LogProbabilityRequest,
        disallowed_token_ids: &Arc<BTreeSet<u32>>,
        output_constraint: &mut OutputConstraint<TTokenConstraint>,
        pending_constraint_error: &mut Option<TTokenConstraint::Error>,
        sequence_position: u32,
    ) -> SequenceReadout {
        if let LogProbabilityRequest::SelectedLogits { token_ids } = log_probability_request {
            return SequenceReadout::LastNewTokenSelectedLogits {
                token_ids: Arc::clone(token_ids),
            };
        }

        let sampling_mode = match (sampler.logit_readout(), log_probability_request) {
            (SamplerLogitReadout::HighestAllowedLogit, LogProbabilityRequest::Omitted) => {
                if matches!(output_constraint, OutputConstraint::Unconstrained)
                    && disallowed_token_ids.is_empty()
                {
                    return SequenceReadout::LastNewTokenHighestVocabularyLogit;
                }
                RowSamplingMode::Greedy
            }
            (SamplerLogitReadout::TopKTopPSampled(spec), LogProbabilityRequest::Omitted) => {
                RowSamplingMode::TopKTopP(spec)
            }
            _ => return SequenceReadout::LastNewTokenLogits,
        };

        let allowed_token_mask = match output_constraint {
            OutputConstraint::Unconstrained => None,
            OutputConstraint::Constrained { token_constraint } => {
                match token_constraint.compute_allowed_token_ids() {
                    Ok(allowed) => Some(Arc::new(allowed)),
                    Err(error) => {
                        *pending_constraint_error = Some(error);
                        return SequenceReadout::Nothing;
                    }
                }
            }
        };

        SequenceReadout::LastNewTokenSampled {
            sampling: sampling_mode,
            allowed_token_mask,
            disallowed_token_ids: Arc::clone(disallowed_token_ids),
            sequence_position,
        }
    }

    fn sample_next_token(
        &mut self,
        model_logits: &ModelLogits,
        sampled_token_position: u32,
    ) -> TokenSamplingOutcome<TTokenConstraint::Error> {
        let vocabulary_token_ids = Arc::clone(&self.vocabulary_token_ids);

        let generated_token = match model_logits {
            ModelLogits::HighestVocabularyLogit(logits) => {
                let sampled_token_logit = self.sampler.sample(logits, sampled_token_position);

                Ok(GeneratedToken {
                    token_id: sampled_token_logit.token_id,
                    log_probabilities: self.log_probabilities_of(logits, sampled_token_logit),
                })
            }
            ModelLogits::SampledToken(logits) => {
                let sampled_token_logit = logits.first();

                Ok(GeneratedToken {
                    token_id: sampled_token_logit.token_id,
                    log_probabilities: self.log_probabilities_of(logits, sampled_token_logit),
                })
            }
            ModelLogits::SelectedTokens { best, logits } => Ok(GeneratedToken {
                token_id: best.token_id,
                log_probabilities: GeneratedTokenLogProbabilities::SelectedLogits {
                    logits: logits.clone(),
                },
            }),
            ModelLogits::FullLogitRow(logits) => logits
                .retaining(|token_id| vocabulary_token_ids.contains(token_id))
                .map_err(GenerationFailure::Sampling)
                .and_then(|vocabulary_logits| {
                    let sampling_logits = match &mut self.output_constraint {
                        OutputConstraint::Unconstrained => {
                            if self.disallowed_token_ids.is_empty() {
                                Ok(Cow::Borrowed(&vocabulary_logits))
                            } else {
                                vocabulary_logits
                                    .retaining(|token_id| {
                                        !self.disallowed_token_ids.contains(&token_id)
                                    })
                                    .map(Cow::Owned)
                                    .map_err(GenerationFailure::Sampling)
                            }
                        }
                        OutputConstraint::Constrained { token_constraint } => token_constraint
                            .compute_allowed_token_ids()
                            .map_err(GenerationFailure::TokenConstraint)
                            .and_then(|allowed| {
                                vocabulary_logits
                                    .retaining(|token_id| {
                                        allowed.contains(token_id)
                                            && !self.disallowed_token_ids.contains(&token_id)
                                    })
                                    .map(Cow::Owned)
                                    .map_err(GenerationFailure::Sampling)
                            }),
                    };

                    sampling_logits.map(|sampling_logits| {
                        let sampled_token_logit = self
                            .sampler
                            .sample(&sampling_logits, sampled_token_position);

                        GeneratedToken {
                            token_id: sampled_token_logit.token_id,
                            log_probabilities: self
                                .log_probabilities_of(&vocabulary_logits, sampled_token_logit),
                        }
                    })
                }),
        };

        generated_token.map_or_else(TokenSamplingOutcome::Failed, |token| {
            self.apply_generated_token(token)
        })
    }
}
