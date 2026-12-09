use std::iter;
use std::mem;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_admission_controller::admission_controller::AdmissionController;
use mist_admission_controller::submission_outcome::SubmissionOutcome;
use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout_shape::SequenceReadoutShape;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_step_scheduler::step_scheduler::StepScheduler;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::admission_demand::AdmissionDemand;
use crate::admitted_sequence::AdmittedSequence;
use crate::decision_id::DecisionId;
use crate::decision_rows_validation_context::DecisionRowsValidationContext;
use crate::engine_occupancy::EngineOccupancy;
use crate::engine_step_events::EngineStepEvents;
use crate::finished_sequence_memory::FinishedSequenceMemory;
use crate::generation_id::GenerationId;
use crate::generation_request::GenerationRequest;
use crate::inference_engine_error::InferenceEngineError;
use crate::inference_engine_plan::InferenceEnginePlan;
use crate::pending_sequence::PendingSequence;
use crate::planned_decision_fork::PlannedDecisionFork;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_output::SequenceStepOutput;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::step_participation::StepParticipation;
use crate::validated_decision_rows_request::ValidatedDecisionRowsRequest;

type EngineError<TBackend> = InferenceEngineError<<TBackend as Backend>::Error>;

pub struct InferenceEngine<TBackend: Backend, TTokenConstraint: TokenConstraint> {
    backend: TBackend,
    admission_controller: AdmissionController<PendingSequence<TTokenConstraint>>,
    step_scheduler: StepScheduler,
    tokens_per_kv_page: NonZeroUsize,
    state_snapshot_interval_tokens: NonZeroUsize,
    snapshot_kv_pages_per_fork: usize,
    admitted_sequences: Vec<AdmittedSequence<TTokenConstraint>>,
    next_arrival_index: u64,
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
            tokens_per_kv_page,
            state_snapshot_interval_tokens,
            snapshot_kv_pages_per_fork,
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
            ),
            step_scheduler: *step_scheduler,
            tokens_per_kv_page: *tokens_per_kv_page,
            state_snapshot_interval_tokens: *state_snapshot_interval_tokens,
            snapshot_kv_pages_per_fork: *snapshot_kv_pages_per_fork,
            admitted_sequences: Vec::new(),
            next_arrival_index: 0,
        })
    }

    #[must_use]
    pub fn decision_rows_validation_context(&self) -> DecisionRowsValidationContext {
        DecisionRowsValidationContext {
            embedding_row_count: self.backend.embedding_row_count(),
            vocabulary_token_ids: Arc::clone(self.backend.vocabulary_token_ids()),
            snapshot_kv_pages_per_fork: self.snapshot_kv_pages_per_fork,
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
    pub fn occupancy(&self) -> EngineOccupancy {
        let admitted_decisions = self
            .admitted_sequences
            .iter()
            .filter(|admitted_sequence| matches!(admitted_sequence, AdmittedSequence::Decision(_)))
            .count();

        EngineOccupancy {
            kv_memory: self.admission_controller.kv_memory.occupancy(),
            queued_requests: self.admission_controller.queued_request_count(),
            admitted_generations: self
                .admitted_sequences
                .len()
                .saturating_sub(admitted_decisions),
            admitted_decisions,
        }
    }

    /// # Errors
    ///
    /// Returns [`InferenceEngineError::DecisionRowsValidationContextDiffers`] when the request was validated for another vocabulary or embedding row count than the engine's, or the [`InferenceEngineError`] of a worst case or snapshot page count that does not fit in 64 bits.
    pub fn replanned_decision_rows(
        &self,
        ValidatedDecisionRowsRequest {
            validation_context,
            request,
            worst_case_token_count,
            ..
        }: &ValidatedDecisionRowsRequest,
    ) -> Result<ValidatedDecisionRowsRequest, InferenceEngineError<TBackend::Error>> {
        let validation_context_of_engine = self.decision_rows_validation_context();

        if validation_context.embedding_row_count
            == validation_context_of_engine.embedding_row_count
            && validation_context.vocabulary_token_ids
                == validation_context_of_engine.vocabulary_token_ids
        {
            self.planned_decision_rows(request.clone(), *worst_case_token_count)
        } else {
            Err(InferenceEngineError::DecisionRowsValidationContextDiffers {
                validation_context_of_request: Box::new(validation_context.clone()),
                validation_context_of_engine: Box::new(validation_context_of_engine),
            })
        }
    }

    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of the backend when the step cannot be run or returns other outputs than the step scheduled, of a sequence position the backend cannot address, of filled KV pages the KV memory cannot cache, or of a finished sequence or queued request admission control cannot release or reserve.
    pub fn step(
        &mut self,
    ) -> Result<EngineStepEvents<TTokenConstraint::Error>, InferenceEngineError<TBackend::Error>>
    {
        let token_counts = self.step_scheduler.token_counts_to_compute(
            &self
                .admitted_sequences
                .iter()
                .map(AdmittedSequence::token_counts)
                .collect::<Vec<SequenceTokenCounts>>(),
        );
        let state_snapshot_interval_tokens = self.state_snapshot_interval_tokens;
        let kv_memory = &mut self.admission_controller.kv_memory;
        let mut sequences = Vec::new();

        self.admitted_sequences
            .iter()
            .zip(token_counts)
            .map(|(admitted_sequence, token_count)| match token_count {
                0 => Ok(StepParticipation::NotScheduled),
                _ => admitted_sequence
                    .plan_step(token_count, state_snapshot_interval_tokens, kv_memory)
                    .map(
                        |SequenceStepPlan {
                             scheduled_sequence,
                             commit,
                         }| {
                            sequences.push(scheduled_sequence);

                            StepParticipation::Scheduled(commit)
                        },
                    ),
            })
            .collect::<Result<Vec<StepParticipation>, _>>()
            .map_err(InferenceEngineError::SequencePositionExceedsU32)
            .and_then(|assignments| {
                let scheduled_sequence_count = sequences.len();
                let requested_readout_shapes: Vec<SequenceReadoutShape> = sequences
                    .iter()
                    .map(
                        |ScheduledSequence {
                             readout,
                             new_token_ids,
                             ..
                         }| readout.output_shape(new_token_ids.len()),
                    )
                    .collect();

                self.backend
                    .run_step(&BackendStep { sequences })
                    .map_err(InferenceEngineError::BackendStepFailed)
                    .and_then(
                        |BackendStepOutput {
                             sequences: readout_outputs,
                         }| {
                            let output_sequence_count = readout_outputs.len();
                            let mut readout_outputs = readout_outputs.into_iter();

                            assignments
                                .into_iter()
                                .map(|assignment| match assignment {
                                    StepParticipation::NotScheduled => {
                                        Some(SequenceStepOutput::NotScheduled)
                                    }
                                    StepParticipation::Scheduled(commit) => readout_outputs
                                        .next()
                                        .map(|readout_output| SequenceStepOutput::Computed {
                                            commit,
                                            readout_output,
                                        }),
                                })
                                .collect::<Option<Vec<SequenceStepOutput>>>()
                                .filter(|_| readout_outputs.next().is_none())
                                .ok_or(InferenceEngineError::BackendOutputCountMismatch {
                                    scheduled_sequence_count,
                                    output_sequence_count,
                                })
                        },
                    )
                    .and_then(|sequence_step_outputs| {
                        let returned_readout_shapes: Vec<SequenceReadoutShape> =
                            sequence_step_outputs
                                .iter()
                                .filter_map(SequenceStepOutput::readout_shape)
                                .collect();

                        (returned_readout_shapes == requested_readout_shapes)
                            .then_some(sequence_step_outputs)
                            .ok_or(InferenceEngineError::BackendReadoutShapesMismatch {
                                requested_readout_shapes,
                                returned_readout_shapes,
                            })
                    })
                    .and_then(|sequence_step_outputs| self.advance_sequences(sequence_step_outputs))
            })
    }

    /// # Errors
    ///
    /// Returns [`InferenceEngineError::AdmissionControllerFailedOnSubmission`] when admission control cannot reserve memory for the request, which leaves the engine inconsistent. Otherwise returns, inside it, the [`InferenceEngineError`] of a row without tokens, of a readout offset in the shared prefix, outside its row or out of order, of a token outside the embedding or one the vocabulary assigns no token to, of a worst case that does not fit in 64 bits, or of a request that admission control rejects.
    pub fn submit_decision_rows(
        &mut self,
        request: DecisionRowsRequest,
    ) -> Result<Result<DecisionId, EngineError<TBackend>>, EngineError<TBackend>> {
        match self.validated_decision_rows(request) {
            Err(rejection) => Ok(Err(rejection)),
            Ok(validated_request) => {
                self.submit_decision_rows_validated_for_engine(validated_request)
            }
        }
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
                    PendingSequence::Generation {
                        generation_id,
                        request,
                    },
                    admission_demand,
                )
                .map(|admission| admission.map(|()| generation_id)),
        }
    }

    /// # Errors
    ///
    /// Returns [`InferenceEngineError::AdmissionControllerFailedOnSubmission`] when admission control cannot reserve memory for the request, which leaves the engine inconsistent. Otherwise returns, inside it, [`InferenceEngineError::DecisionRowsValidationContextDiffers`] when the request was validated for another vocabulary, embedding row count or snapshot pages per fork than the engine's, or the [`InferenceEngineError`] of a request that admission control rejects.
    pub fn submit_validated_decision_rows(
        &mut self,
        validated_request: &ValidatedDecisionRowsRequest,
    ) -> Result<Result<DecisionId, EngineError<TBackend>>, EngineError<TBackend>> {
        let validation_context_of_engine = self.decision_rows_validation_context();

        if validated_request.validation_context == validation_context_of_engine {
            self.submit_decision_rows_validated_for_engine(validated_request.clone())
        } else {
            Ok(Err(
                InferenceEngineError::DecisionRowsValidationContextDiffers {
                    validation_context_of_request: Box::new(
                        validated_request.validation_context.clone(),
                    ),
                    validation_context_of_engine: Box::new(validation_context_of_engine),
                },
            ))
        }
    }

    /// # Errors
    ///
    /// Returns the [`InferenceEngineError`] of a row without tokens, of a readout offset in the shared prefix, outside its row or out of order, of a token outside the embedding or one the vocabulary assigns no token to, or of a worst case that does not fit in 64 bits.
    pub fn validated_decision_rows(
        &self,
        request: DecisionRowsRequest,
    ) -> Result<ValidatedDecisionRowsRequest, InferenceEngineError<TBackend::Error>> {
        let DecisionRowsRequest {
            shared_prefix_token_ids,
            first_row,
            later_rows,
        } = &request;

        for (row_index, row) in iter::once(first_row).chain(later_rows).enumerate() {
            Self::validate_decision_row(row_index, shared_prefix_token_ids.len(), row)?;
        }

        self.ensure_token_ids_in_vocabulary(shared_prefix_token_ids.iter().chain(
            iter::once(first_row).chain(later_rows).flat_map(
                |DecisionRow {
                     suffix_token_ids: token_ids,
                     ..
                 }| token_ids,
            ),
        ))?;

        let worst_case_token_count = later_rows
            .iter()
            .map(
                |DecisionRow {
                     suffix_token_ids: token_ids,
                     ..
                 }| token_ids.len(),
            )
            .fold(first_row.suffix_token_ids.len(), usize::max)
            .saturating_add(shared_prefix_token_ids.len());

        self.planned_decision_rows(request, worst_case_token_count)
    }

    fn admission_demand(
        worst_case_token_count: usize,
        private_snapshot_kv_page_count: usize,
    ) -> Result<AdmissionDemand, InferenceEngineError<TBackend::Error>> {
        u64::try_from(worst_case_token_count)
            .map_err(InferenceEngineError::WorstCaseTokenCountExceedsU64)
            .and_then(|worst_case_token_count| {
                u64::try_from(private_snapshot_kv_page_count)
                    .map_err(InferenceEngineError::PrivateSnapshotKvPageCountExceedsU64)
                    .map(|private_snapshot_kv_page_count| AdmissionDemand {
                        worst_case_token_count,
                        private_snapshot_kv_page_count,
                    })
            })
    }

    fn advance_sequences(
        &mut self,
        sequence_step_outputs: Vec<SequenceStepOutput>,
    ) -> Result<EngineStepEvents<TTokenConstraint::Error>, InferenceEngineError<TBackend::Error>>
    {
        let mut events = EngineStepEvents {
            completed_decision_rows: Vec::new(),
            generation_events: Vec::new(),
        };
        let mut continuing_sequences = Vec::new();
        let mut finished_sequence_memories = Vec::new();
        let kv_memory = &mut self.admission_controller.kv_memory;
        let tokens_per_kv_page = self.tokens_per_kv_page;

        mem::take(&mut self.admitted_sequences)
            .into_iter()
            .zip(sequence_step_outputs)
            .try_for_each(
                |(admitted_sequence, sequence_step_output)| match sequence_step_output {
                    SequenceStepOutput::NotScheduled => {
                        continuing_sequences.push(admitted_sequence);

                        Ok(())
                    }
                    SequenceStepOutput::Computed {
                        commit,
                        readout_output,
                    } => admitted_sequence
                        .advance(
                            commit,
                            readout_output,
                            kv_memory,
                            tokens_per_kv_page,
                            &mut events,
                        )
                        .map(|sequence_advance| match sequence_advance {
                            SequenceAdvance::Continuing(admitted_sequence) => {
                                continuing_sequences.push(admitted_sequence);
                            }
                            SequenceAdvance::Ended(finished_sequence_memory) => {
                                finished_sequence_memories.push(finished_sequence_memory);
                            }
                        }),
                },
            )
            .and_then(|()| {
                self.admitted_sequences = continuing_sequences;

                finished_sequence_memories.into_iter().try_for_each(
                    |FinishedSequenceMemory {
                         private_reservation,
                         referenced_node_path,
                     }| {
                        self.admission_controller
                            .finish_sequence(private_reservation, &referenced_node_path)
                            .map_err(InferenceEngineError::FinishedSequenceReleaseFailed)
                            .map(|admitted_requests| {
                                self.admitted_sequences
                                    .extend(admitted_requests.into_iter().map(
                                        |admitted_request| {
                                            AdmittedSequence::new(
                                                admitted_request,
                                                self.backend.vocabulary_token_ids(),
                                            )
                                        },
                                    ));
                            })
                    },
                )
            })
            .map(|()| events)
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
            ..
        }: &GenerationRequest<TTokenConstraint>,
    ) -> Result<AdmissionDemand, InferenceEngineError<TBackend::Error>> {
        let prompt_token_count = prompt_token_ids.len();
        let max_generated_token_count = *max_generated_token_count;

        if prompt_token_count == 0 {
            return Err(InferenceEngineError::EmptyPrompt);
        }

        self.ensure_token_ids_in_vocabulary(prompt_token_ids)?;

        prompt_token_count
            .checked_add(max_generated_token_count.get())
            .ok_or(InferenceEngineError::WorstCaseTokenCountOverflow {
                prompt_token_count,
                max_generated_token_count,
            })
            .and_then(|worst_case_token_count| Self::admission_demand(worst_case_token_count, 0))
    }

    fn planned_decision_rows(
        &self,
        request: DecisionRowsRequest,
        worst_case_token_count: usize,
    ) -> Result<ValidatedDecisionRowsRequest, InferenceEngineError<TBackend::Error>> {
        let planned_fork =
            PlannedDecisionFork::of_request(&request, self.snapshot_kv_pages_per_fork);

        Self::admission_demand(
            worst_case_token_count,
            planned_fork.snapshot_kv_page_count(),
        )
        .map(|admission_demand| ValidatedDecisionRowsRequest {
            validation_context: self.decision_rows_validation_context(),
            request,
            planned_fork,
            admission_demand,
            worst_case_token_count,
        })
    }

    fn submit_decision_rows_validated_for_engine(
        &mut self,
        ValidatedDecisionRowsRequest {
            request,
            planned_fork,
            admission_demand,
            ..
        }: ValidatedDecisionRowsRequest,
    ) -> Result<Result<DecisionId, EngineError<TBackend>>, EngineError<TBackend>> {
        let decision_id = DecisionId {
            arrival_index: self.next_arrival_index,
        };

        self.submit_for_admission(
            PendingSequence::Decision {
                decision_id,
                request,
                planned_fork,
            },
            admission_demand,
        )
        .map(|admission| admission.map(|()| decision_id))
    }

    fn submit_for_admission(
        &mut self,
        pending_sequence: PendingSequence<TTokenConstraint>,
        AdmissionDemand {
            worst_case_token_count,
            private_snapshot_kv_page_count,
        }: AdmissionDemand,
    ) -> Result<Result<(), EngineError<TBackend>>, EngineError<TBackend>> {
        self.admission_controller
            .submit(
                pending_sequence,
                worst_case_token_count,
                private_snapshot_kv_page_count,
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

    fn validate_decision_row(
        row_index: usize,
        shared_prefix_token_count: usize,
        DecisionRow {
            suffix_token_ids,
            readout,
        }: &DecisionRow,
    ) -> Result<(), InferenceEngineError<TBackend::Error>> {
        if suffix_token_ids.is_empty() {
            return Err(InferenceEngineError::DecisionRowWithoutTokens { row_index });
        }

        match readout {
            DecisionRowReadout::FinalHiddenStates { row_token_offsets } => {
                let row_token_count =
                    shared_prefix_token_count.saturating_add(suffix_token_ids.len());

                if let Some(&row_token_offset) = row_token_offsets
                    .iter()
                    .find(|row_token_offset| **row_token_offset < shared_prefix_token_count)
                {
                    return Err(
                        InferenceEngineError::DecisionRowReadoutOffsetInSharedPrefix {
                            row_index,
                            row_token_offset,
                            shared_prefix_token_count,
                        },
                    );
                }

                if let Some(&row_token_offset) = row_token_offsets
                    .iter()
                    .find(|row_token_offset| **row_token_offset >= row_token_count)
                {
                    return Err(InferenceEngineError::DecisionRowReadoutOffsetOutsideRow {
                        row_index,
                        row_token_offset,
                        row_token_count,
                    });
                }

                if row_token_offsets
                    .windows(2)
                    .any(|pair| pair.first() >= pair.last())
                {
                    return Err(
                        InferenceEngineError::DecisionRowReadoutOffsetsNotStrictlyIncreasing {
                            row_index,
                        },
                    );
                }

                Ok(())
            }
            DecisionRowReadout::LastTokenLogits => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::convert::Infallible;
    use std::iter;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::backend_profile::BackendProfile;
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
    use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model::Qwen3_5ReferenceModel;
    use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
    use mist_serving_capacity_plan_tests::tiny_backend_profile::tiny_backend_profile;
    use mist_serving_capacity_plan_tests::tiny_capacity_plan::tiny_capacity_plan;
    use mist_serving_capacity_plan_tests::tiny_long_context_capacity_plan::tiny_long_context_capacity_plan;
    use mist_token_byte_table::token_byte_table::TokenByteTable;
    use mist_token_byte_table::token_bytes::TokenBytes;
    use mist_token_constraint::output_grammar::OutputGrammar;
    use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
    use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
    use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
    use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
    use mist_token_sampler::finite_logits_error::FiniteLogitsError;
    use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
    use mist_tokenized_decision_request::decision_row::DecisionRow;
    use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
    use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
    use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
    use mist_tokenizer_fixtures::tiny_token_byte_table::tiny_token_byte_table;

    use super::InferenceEngine;
    use crate::completed_decision_rows::CompletedDecisionRows;
    use crate::decision_id::DecisionId;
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
        model: Qwen3_5ReferenceModel,
    ) -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        engine_restricted_to(model, tiny_vocabulary_token_ids())
    }

    fn engine_restricted_to(
        Qwen3_5ReferenceModel { transformer }: Qwen3_5ReferenceModel,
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

    fn long_context_engine() -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        InferenceEngine::new(
            ReferenceBackend::new(
                Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
                    .unwrap()
                    .transformer,
                tiny_backend_profile(),
                Arc::new(tiny_vocabulary_token_ids()),
            )
            .unwrap(),
            &planned(&tiny_long_context_capacity_plan(), &tiny_backend_profile()),
        )
        .unwrap()
    }

    fn hidden_state_row(token_ids: Vec<u32>, row_token_offsets: Vec<usize>) -> DecisionRow {
        DecisionRow {
            suffix_token_ids: token_ids,
            readout: DecisionRowReadout::FinalHiddenStates { row_token_offsets },
        }
    }

    fn decision_rows_request(
        shared_prefix_token_ids: Vec<u32>,
        first_row: DecisionRow,
        later_rows: Vec<DecisionRow>,
    ) -> DecisionRowsRequest {
        DecisionRowsRequest {
            shared_prefix_token_ids,
            first_row,
            later_rows,
        }
    }

    fn decision_row_outputs(
        engine: &mut InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint>,
        decision_id: DecisionId,
    ) -> Vec<DecisionRowReadoutVectors> {
        iter::repeat_with(|| engine.step().unwrap().completed_decision_rows)
            .flatten()
            .find_map(
                |CompletedDecisionRows {
                     decision_id: completed_decision_id,
                     row_readout_vectors,
                 }| {
                    (completed_decision_id == decision_id).then_some(row_readout_vectors)
                },
            )
            .unwrap()
    }

    fn two_row_decision_request() -> DecisionRowsRequest {
        decision_rows_request(
            vec![1, 2, 3],
            hidden_state_row(vec![4, 5], vec![3, 4]),
            vec![hidden_state_row(vec![6, 7, 8], vec![5])],
        )
    }

    fn two_row_decision_outputs_alone() -> Vec<DecisionRowReadoutVectors> {
        vec![
            DecisionRowReadoutVectors {
                vectors: tiny_final_hidden_states(&[1, 2, 3, 4, 5], &[3, 4]),
            },
            DecisionRowReadoutVectors {
                vectors: tiny_final_hidden_states(&[1, 2, 3, 6, 7, 8], &[5]),
            },
        ]
    }

    fn tiny_final_hidden_states(token_ids: &[u32], positions: &[usize]) -> Vec<Vec<f64>> {
        let final_hidden_states = Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
            .unwrap()
            .transformer
            .final_hidden_states(token_ids)
            .unwrap();

        positions
            .iter()
            .map(|position| final_hidden_states.get(*position).unwrap().clone())
            .collect()
    }

    fn tiny_vocabulary_token_ids() -> AllowedTokenIdSet {
        tiny_token_byte_table().unwrap().vocabulary_token_ids()
    }

    fn tiny_engine() -> InferenceEngine<ReferenceBackend, LlguidanceTokenConstraint> {
        engine(Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap())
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
            sampler: Box::new(GreedySampler),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request: LogProbabilityRequest::Omitted,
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
            Qwen3_5ReferenceModel::load_tiny_untied_synthetic_shard_with_non_finite_embedding_row(
                5,
            )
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
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap(),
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
                    Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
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
                Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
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
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap(),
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
    fn decision_rows_read_the_final_hidden_states_of_their_prefix_and_row_alone() {
        let mut engine = long_context_engine();
        let decision_id = engine
            .submit_decision_rows(two_row_decision_request())
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            two_row_decision_outputs_alone()
        );
    }

    #[test]
    fn decision_rows_batched_with_a_generation_read_what_they_read_alone() {
        let mut engine = long_context_engine();

        engine
            .submit_generation(greedy_request(vec![9, 10], 4, BTreeSet::new()))
            .unwrap()
            .unwrap();

        let decision_id = engine
            .submit_decision_rows(two_row_decision_request())
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            two_row_decision_outputs_alone()
        );
    }

    #[test]
    fn validated_decision_rows_read_the_final_hidden_states_of_their_prefix_and_row() {
        let mut engine = long_context_engine();
        let validated_request = engine
            .validated_decision_rows(two_row_decision_request())
            .unwrap();
        let decision_id = engine
            .submit_validated_decision_rows(&validated_request)
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            two_row_decision_outputs_alone()
        );
    }

    #[test]
    fn decision_rows_validated_for_another_vocabulary_are_rejected() {
        let validated_request = tiny_engine()
            .validated_decision_rows(two_row_decision_request())
            .unwrap();
        let mut engine_of_another_vocabulary = engine_restricted_to(
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap(),
            AllowedTokenIdSet {
                bit_words: vec![u32::MAX ^ 1_u32.checked_shl(7).unwrap()],
            },
        );

        assert!(matches!(
            engine_of_another_vocabulary.submit_validated_decision_rows(&validated_request),
            Ok(Err(
                InferenceEngineError::DecisionRowsValidationContextDiffers { .. }
            ))
        ));
    }

    #[test]
    fn decision_rows_replanned_for_an_engine_of_their_vocabulary_read_what_they_read_alone() {
        let validated_request = tiny_engine()
            .validated_decision_rows(two_row_decision_request())
            .unwrap();
        let mut engine = long_context_engine();
        let replanned_request = engine.replanned_decision_rows(&validated_request).unwrap();
        let decision_id = engine
            .submit_validated_decision_rows(&replanned_request)
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            two_row_decision_outputs_alone()
        );
    }

    #[test]
    fn decision_rows_replanned_for_an_engine_of_another_vocabulary_are_rejected() {
        let validated_request = tiny_engine()
            .validated_decision_rows(two_row_decision_request())
            .unwrap();
        let engine_of_another_vocabulary = engine_restricted_to(
            Qwen3_5ReferenceModel::load_tiny_synthetic_shard().unwrap(),
            AllowedTokenIdSet {
                bit_words: vec![u32::MAX ^ 1_u32.checked_shl(7).unwrap()],
            },
        );

        assert!(matches!(
            engine_of_another_vocabulary.replanned_decision_rows(&validated_request),
            Err(InferenceEngineError::DecisionRowsValidationContextDiffers { .. })
        ));
    }

    #[test]
    fn forked_decision_rows_of_the_served_context_read_what_they_read_alone() {
        let served_context_tokens =
            usize::try_from(tiny_long_context_capacity_plan().served_context_tokens).unwrap();
        let last_position = served_context_tokens.checked_sub(1).unwrap();
        let shared_prefix_token_ids = vec![1; served_context_tokens.checked_sub(2).unwrap()];
        let first_row_token_ids = vec![4, 5];
        let later_row_token_ids = vec![6, 7];
        let mut engine = long_context_engine();
        let decision_id = engine
            .submit_decision_rows(decision_rows_request(
                shared_prefix_token_ids.clone(),
                hidden_state_row(first_row_token_ids.clone(), vec![last_position]),
                vec![hidden_state_row(
                    later_row_token_ids.clone(),
                    vec![last_position],
                )],
            ))
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            [first_row_token_ids, later_row_token_ids].map(|row_token_ids| {
                DecisionRowReadoutVectors {
                    vectors: tiny_final_hidden_states(
                        &[shared_prefix_token_ids.as_slice(), &row_token_ids].concat(),
                        &[last_position],
                    ),
                }
            })
        );
    }

    #[test]
    fn decision_prefix_is_computed_once_for_all_rows() {
        let mut engine = long_context_engine();
        let decision_id = engine
            .submit_decision_rows(two_row_decision_request())
            .unwrap()
            .unwrap();

        decision_row_outputs(&mut engine, decision_id);

        assert_eq!(engine.backend.forwarded_token_count(), 8);
    }

    #[test]
    fn decision_rows_without_a_shared_prefix_each_start_from_a_zeroed_state() {
        let mut engine = long_context_engine();
        let decision_id = engine
            .submit_decision_rows(decision_rows_request(
                Vec::new(),
                hidden_state_row(vec![1, 2], vec![1]),
                vec![hidden_state_row(vec![3], vec![0])],
            ))
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            vec![
                DecisionRowReadoutVectors {
                    vectors: tiny_final_hidden_states(&[1, 2], &[1]),
                },
                DecisionRowReadoutVectors {
                    vectors: tiny_final_hidden_states(&[3], &[0]),
                },
            ]
        );
    }

    #[test]
    fn decision_row_reads_the_logits_of_its_last_token() {
        let mut engine = long_context_engine();
        let decision_id = engine
            .submit_decision_rows(decision_rows_request(
                vec![1, 2],
                DecisionRow {
                    suffix_token_ids: vec![3, 4],
                    readout: DecisionRowReadout::LastTokenLogits,
                },
                Vec::new(),
            ))
            .unwrap()
            .unwrap();

        assert_eq!(
            decision_row_outputs(&mut engine, decision_id),
            vec![DecisionRowReadoutVectors {
                vectors: Qwen3_5ReferenceModel::load_tiny_synthetic_shard()
                    .unwrap()
                    .transformer
                    .logits_per_position(&[1, 2, 3, 4])
                    .unwrap()
                    .split_off(3),
            }]
        );
    }

    #[test]
    fn occupancy_counts_admitted_decisions_apart_from_generations() {
        let mut engine = long_context_engine();

        engine
            .submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2], vec![1]),
                Vec::new(),
            ))
            .unwrap()
            .unwrap();

        let occupancy = engine.occupancy();

        assert_eq!(
            [occupancy.admitted_decisions, occupancy.admitted_generations],
            [1, 0]
        );
    }

    #[test]
    fn decision_row_without_tokens_is_rejected() {
        assert!(matches!(
            long_context_engine().submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2], vec![1]),
                vec![hidden_state_row(Vec::new(), Vec::new())],
            )),
            Ok(Err(InferenceEngineError::DecisionRowWithoutTokens {
                row_index: 1
            }))
        ));
    }

    #[test]
    fn decision_readout_offset_outside_its_row_is_rejected() {
        assert!(matches!(
            long_context_engine().submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2, 3], vec![3]),
                Vec::new(),
            )),
            Ok(Err(
                InferenceEngineError::DecisionRowReadoutOffsetOutsideRow {
                    row_index: 0,
                    row_token_offset: 3,
                    row_token_count: 3,
                }
            ))
        ));
    }

    #[test]
    fn decision_readout_offset_in_the_shared_prefix_is_rejected() {
        assert!(matches!(
            long_context_engine().submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2, 3], vec![0]),
                Vec::new(),
            )),
            Ok(Err(
                InferenceEngineError::DecisionRowReadoutOffsetInSharedPrefix {
                    row_index: 0,
                    row_token_offset: 0,
                    shared_prefix_token_count: 1,
                }
            ))
        ));
    }

    #[test]
    fn decision_readout_offsets_out_of_order_are_rejected() {
        assert!(matches!(
            long_context_engine().submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2, 3], vec![2, 1]),
                Vec::new(),
            )),
            Ok(Err(
                InferenceEngineError::DecisionRowReadoutOffsetsNotStrictlyIncreasing {
                    row_index: 0
                }
            ))
        ));
    }

    #[test]
    fn decision_token_outside_the_embedding_is_rejected() {
        assert!(matches!(
            long_context_engine().submit_decision_rows(decision_rows_request(
                vec![1],
                hidden_state_row(vec![2], vec![1]),
                vec![hidden_state_row(vec![u32::MAX], vec![1])],
            )),
            Ok(Err(InferenceEngineError::PromptTokenIdOutsideEmbedding {
                token_id: u32::MAX,
                ..
            }))
        ));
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
    fn engine_without_generations_has_no_work() {
        assert!(!tiny_engine().has_work());
    }
}
