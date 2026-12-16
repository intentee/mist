use std::collections::BTreeSet;
use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::FromRequest;
use axum::extract::Request;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend::backend::Backend;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_decision_codec::decision_branch_logits::DecisionBranchLogits;
use mist_decision_codec::decision_probability_aggregator::DecisionProbabilityAggregator;
use mist_decision_codec::decision_prompt_branch::DecisionPromptBranch;
use mist_decision_codec::decision_prompt_encoder::DecisionPromptEncoder;
use mist_decision_codec::decision_question_input::DecisionQuestionInput;
use mist_decision_codec::decision_question_result::DecisionQuestionResult;
use mist_decision_codec::option_label_entry::OptionLabelEntry;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_generation_over_engine_client::completed_generation::CompletedGeneration;
use mist_generation_over_engine_client::decoded_output::DecodedOutput;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_generation_over_engine_client::generation_gateway_error::GenerationGatewayError;
use mist_generation_over_engine_client::generation_specification::GenerationSpecification;
use mist_generation_over_engine_client::output_format::OutputFormat;
use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_logit::TokenLogit;

use crate::decision_api_error::DecisionApiError;
use crate::decision_escalation_failure::DecisionEscalationFailure;
use crate::decision_escalation_result::DecisionEscalationResult;
use crate::decision_question_response::DecisionQuestionResponse;
use crate::systemone_request::SystemOneRequest;
use crate::systemone_response::SystemOneResponse;

fn append_decoded_segment(
    in_content: bool,
    reasoning: &mut String,
    content: &mut String,
    segment: &str,
) {
    if in_content {
        content.push_str(segment);
    } else {
        reasoning.push_str(segment);
    }
}

fn build_closing_prompt_token_ids(
    mut prompt_token_ids: Vec<u32>,
    output_tokens: &[GeneratedToken],
    thinking_end_token_id: u32,
    saw_thinking_end: bool,
) -> Vec<u32> {
    prompt_token_ids.extend(
        output_tokens
            .iter()
            .map(|&GeneratedToken { token_id, .. }| token_id),
    );
    if !saw_thinking_end {
        prompt_token_ids.push(thinking_end_token_id);
    }
    prompt_token_ids
}

fn closing_escalation_outcome(
    entries: &[OptionLabelEntry],
    options: &[String],
    output_tokens: &[GeneratedToken],
    reasoning: String,
) -> EscalationOutcome {
    let Some(&GeneratedToken { token_id, .. }) = output_tokens.first() else {
        return EscalationOutcome::Failed(DecisionEscalationFailure::empty_closing_output());
    };
    let matched = entries.iter().enumerate().find_map(
        |(
            index,
            OptionLabelEntry {
                primary_token_id,
                leading_space_token_id,
                ..
            },
        )| {
            (*primary_token_id == token_id || *leading_space_token_id == Some(token_id))
                .then_some(index)
        },
    );
    matched.map_or_else(
        || {
            EscalationOutcome::Failed(DecisionEscalationFailure::unexpected_closing_token(
                token_id,
            ))
        },
        |selected_option_index| {
            let selected_option = options
                .get(selected_option_index)
                .cloned()
                .unwrap_or_default();
            EscalationOutcome::Completed(DecisionEscalationResult {
                selected_option_index,
                selected_option,
                reasoning,
            })
        },
    )
}

fn decode_thinking_output(
    thinking_end_token_id: u32,
    DecodedOutput {
        tokens,
        trailing_text,
    }: DecodedOutput,
) -> DecodedThinkingOutput {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut saw_thinking_end = false;
    for token in tokens {
        match token {
            DecodedToken::Control { token_id } => {
                saw_thinking_end |= token_id == thinking_end_token_id;
            }
            DecodedToken::Text { completed_text } => {
                append_decoded_segment(
                    saw_thinking_end,
                    &mut reasoning,
                    &mut content,
                    &completed_text,
                );
            }
        }
    }
    if let Some(trailing) = trailing_text {
        append_decoded_segment(saw_thinking_end, &mut reasoning, &mut content, &trailing);
    }
    DecodedThinkingOutput {
        reasoning,
        content,
        saw_thinking_end,
    }
}

fn escalation_gateway_outcome<TBackend, TCompilerError, TConstraintError>(
    error: GenerationGatewayError<TBackend, TCompilerError, TConstraintError>,
    allow_bad_request_fallback: bool,
) -> Result<EscalationOutcome, DecisionApiError<TBackend, TCompilerError, TConstraintError>>
where
    TBackend: Backend<Error: 'static> + 'static,
    TCompilerError: Error + 'static,
    TConstraintError: Error + 'static,
{
    match error.status_code() {
        StatusCode::SERVICE_UNAVAILABLE | StatusCode::TOO_MANY_REQUESTS => {
            Err(DecisionApiError::GenerationFailed(error))
        }
        StatusCode::BAD_REQUEST if !allow_bad_request_fallback => {
            Err(DecisionApiError::GenerationFailed(error))
        }
        _ => Ok(EscalationOutcome::Failed(DecisionEscalationFailure {
            kind: error.kind(),
            message: error_chain_message(&error),
        })),
    }
}

fn resolve_pass_one_output(
    entries: &[OptionLabelEntry],
    options: &[String],
    DecodedThinkingOutput {
        reasoning,
        content,
        saw_thinking_end,
    }: DecodedThinkingOutput,
) -> PassOneResolution {
    let trimmed = content.trim();
    if let Some(selected_option_index) = entries
        .iter()
        .position(|OptionLabelEntry { label, .. }| label == trimmed)
    {
        let selected_option = options
            .get(selected_option_index)
            .cloned()
            .unwrap_or_default();
        return PassOneResolution::Resolved(EscalationOutcome::Completed(
            DecisionEscalationResult {
                selected_option_index,
                selected_option,
                reasoning,
            },
        ));
    }

    if trimmed.is_empty() {
        PassOneResolution::NeedsClosingPass {
            reasoning,
            saw_thinking_end,
        }
    } else {
        PassOneResolution::Resolved(EscalationOutcome::Failed(
            DecisionEscalationFailure::invalid_option_label(&content),
        ))
    }
}

type ApiError<TBackend, TCompiler> = DecisionApiError<
    TBackend,
    <TCompiler as TokenConstraintCompiler>::Error,
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error,
>;

struct DecodedPassOne {
    output_tokens: Vec<GeneratedToken>,
    decoded_output: DecodedOutput,
}

#[derive(Debug, Eq, PartialEq)]
struct DecodedThinkingOutput {
    reasoning: String,
    content: String,
    saw_thinking_end: bool,
}

#[derive(Debug, Eq, PartialEq)]
enum EscalationOutcome {
    Completed(DecisionEscalationResult),
    Failed(DecisionEscalationFailure),
}

struct ExecutedBranch {
    question_index: usize,
    displayed_option_indices: Vec<usize>,
    token_logits: Vec<TokenLogit>,
}

#[derive(Debug, Eq, PartialEq)]
enum PassOneResolution {
    Resolved(EscalationOutcome),
    NeedsClosingPass {
        reasoning: String,
        saw_thinking_end: bool,
    },
}

/// HTTP handler serving calibrated System-1 decisions at `POST /v1/systemone`.
pub struct DecisionApi<
    TBackend: Backend<Error: 'static>,
    TCompiler: TokenConstraintCompiler,
    TRenderer: ChatPromptRenderer,
> {
    pub generation_gateway: Arc<GenerationGateway<TBackend, TCompiler>>,
    pub served_model_id: String,
    pub end_of_generation_token_ids: BTreeSet<u32>,
    pub thinking_end_token_id: u32,
    pub escalation_max_generated_tokens: NonZeroUsize,
    pub escalation_token_sampling: TokenSampling,
    pub prompt_encoder: DecisionPromptEncoder<TRenderer>,
}

impl<TBackend, TCompiler, TRenderer> DecisionApi<TBackend, TCompiler, TRenderer>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
    TCompiler: TokenConstraintCompiler<
            TokenConstraint: Send + Sync + 'static,
            Error: Send + Sync + 'static,
        > + Send
        + Sync
        + 'static,
    <TCompiler::TokenConstraint as TokenConstraint>::Error: Send + Sync + 'static,
    TRenderer: ChatPromptRenderer + Send + Sync + 'static,
{
    pub fn into_router(self) -> Router {
        Router::new()
            .route("/v1/systemone", post(Self::systemone))
            .with_state(Arc::new(self))
    }

    fn aggregate_question_results(
        &self,
        questions: &[DecisionQuestionInput],
        executed_branches: &[ExecutedBranch],
        temperature: f64,
    ) -> Result<Vec<DecisionQuestionResult>, ApiError<TBackend, TCompiler>> {
        questions
            .iter()
            .enumerate()
            .map(
                |(
                    question_index,
                    DecisionQuestionInput {
                        options,
                        option_scores,
                        ..
                    },
                )| {
                    let entries = self
                        .prompt_encoder
                        .label_table
                        .entries_for_count(options.len())
                        .unwrap_or(&[]);
                    let branch_slices: Vec<DecisionBranchLogits<'_>> = executed_branches
                        .iter()
                        .filter(
                            |ExecutedBranch {
                                 question_index: branch_question_index,
                                 ..
                             }| {
                                *branch_question_index == question_index
                            },
                        )
                        .map(
                            |ExecutedBranch {
                                 displayed_option_indices,
                                 token_logits,
                                 ..
                             }| DecisionBranchLogits {
                                displayed_option_indices: displayed_option_indices.as_slice(),
                                token_logits: token_logits.as_slice(),
                            },
                        )
                        .collect();
                    DecisionProbabilityAggregator::aggregate(
                        options,
                        entries,
                        &branch_slices,
                        temperature,
                        option_scores.as_deref(),
                    )
                    .map_err(DecisionApiError::CodecFailed)
                },
            )
            .collect()
    }

    async fn close_truncated_escalation(
        &self,
        closing_prompt_token_ids: Vec<u32>,
        entries: &[OptionLabelEntry],
        options: &[String],
        reasoning: String,
    ) -> Result<EscalationOutcome, ApiError<TBackend, TCompiler>> {
        let output_grammar =
            DecisionPromptEncoder::<TRenderer>::option_label_grammar_for_entries(entries);
        let closing_result = self
            .generation_gateway
            .generate(GenerationSpecification {
                prompt_token_ids: closing_prompt_token_ids,
                max_generated_token_count: NonZeroUsize::MIN,
                stop_token_ids: self.end_of_generation_token_ids.clone(),
                disallowed_token_ids: Arc::default(),
                single_use_token_ids: BTreeSet::new(),
                token_sampling: TokenSampling::Greedy,
                output_format: OutputFormat::Constrained { output_grammar },
                log_probability_request: LogProbabilityRequest::Omitted,
                explicit_snapshot_prefix_token_counts: Vec::new(),
            })
            .await;

        match closing_result {
            Ok(CompletedGeneration { output_tokens, .. }) => Ok(closing_escalation_outcome(
                entries,
                options,
                &output_tokens,
                reasoning,
            )),
            Err(error) => escalation_gateway_outcome(error, true),
        }
    }

    async fn escalate_question(
        &self,
        state: &str,
        question: &DecisionQuestionInput,
    ) -> Result<EscalationOutcome, ApiError<TBackend, TCompiler>> {
        let entries = self
            .prompt_encoder
            .label_table
            .entries_for_count(question.options.len())
            .unwrap_or(&[]);
        let output_grammar =
            DecisionPromptEncoder::<TRenderer>::escalation_grammar_for_entries(entries);
        future::ready(
            self.prompt_encoder
                .encode_escalation_prompt_for_entries(state, question, entries)
                .map_err(DecisionApiError::CodecFailed),
        )
        .and_then(|prompt_token_ids| async move {
            let pass_one = self
                .generation_gateway
                .generate(GenerationSpecification {
                    prompt_token_ids: prompt_token_ids.clone(),
                    max_generated_token_count: self.escalation_max_generated_tokens,
                    stop_token_ids: self.end_of_generation_token_ids.clone(),
                    disallowed_token_ids: Arc::default(),
                    single_use_token_ids: BTreeSet::from([self.thinking_end_token_id]),
                    token_sampling: self.escalation_token_sampling,
                    output_format: OutputFormat::Constrained { output_grammar },
                    log_probability_request: LogProbabilityRequest::Omitted,
                    explicit_snapshot_prefix_token_counts: Vec::new(),
                })
                .await
                .and_then(
                    |CompletedGeneration {
                         output_tokens,
                         ending,
                         validation_outcome,
                         ..
                     }| {
                        self.generation_gateway
                            .decode_output(&output_tokens, validation_outcome, &ending)
                            .map(|decoded_output| DecodedPassOne {
                                output_tokens,
                                decoded_output,
                            })
                    },
                );

            let DecodedPassOne {
                output_tokens,
                decoded_output,
            } = match pass_one {
                Ok(completed) => completed,
                Err(error) => return escalation_gateway_outcome(error, false),
            };

            let decoded = decode_thinking_output(self.thinking_end_token_id, decoded_output);
            match resolve_pass_one_output(entries, &question.options, decoded) {
                PassOneResolution::Resolved(outcome) => Ok(outcome),
                PassOneResolution::NeedsClosingPass {
                    reasoning,
                    saw_thinking_end,
                } => {
                    let closing_prompt = build_closing_prompt_token_ids(
                        prompt_token_ids,
                        &output_tokens,
                        self.thinking_end_token_id,
                        saw_thinking_end,
                    );
                    self.close_truncated_escalation(
                        closing_prompt,
                        entries,
                        &question.options,
                        reasoning,
                    )
                    .await
                }
            }
        })
        .await
    }

    async fn execute_branch(
        &self,
        DecisionPromptBranch {
            question_index,
            displayed_option_indices,
            prompt_token_ids,
            explicit_snapshot_prefix_token_counts,
            option_label_token_ids,
        }: DecisionPromptBranch,
    ) -> Result<ExecutedBranch, ApiError<TBackend, TCompiler>> {
        let CompletedGeneration { output_tokens, .. } = self
            .generation_gateway
            .generate(GenerationSpecification {
                prompt_token_ids,
                max_generated_token_count: NonZeroUsize::MIN,
                stop_token_ids: BTreeSet::new(),
                disallowed_token_ids: Arc::default(),
                single_use_token_ids: BTreeSet::new(),
                token_sampling: TokenSampling::Greedy,
                output_format: OutputFormat::Unconstrained,
                log_probability_request: LogProbabilityRequest::SelectedLogits {
                    token_ids: option_label_token_ids,
                },
                explicit_snapshot_prefix_token_counts,
            })
            .await
            .map_err(DecisionApiError::GenerationFailed)?;
        let token_logits = output_tokens
            .into_iter()
            .find_map(
                |GeneratedToken {
                     log_probabilities, ..
                 }| log_probabilities.into_selected_logits(),
            )
            .unwrap_or_default();
        Ok(ExecutedBranch {
            question_index,
            displayed_option_indices,
            token_logits,
        })
    }

    async fn systemone(
        State(decision_api): State<Arc<Self>>,
        request: Request,
    ) -> Result<Json<SystemOneResponse>, ApiError<TBackend, TCompiler>> {
        let Json(SystemOneRequest {
            model,
            state,
            questions,
            mode,
            temperature,
            escalate_below_confidence,
        }) = Json::<SystemOneRequest>::from_request(request, &())
            .await
            .map_err(DecisionApiError::RequestBodyRejected)?;

        if model != decision_api.served_model_id {
            return Err(DecisionApiError::UnknownModel {
                requested: model,
                served: decision_api.served_model_id.clone(),
            });
        }
        if let Some(threshold) = escalate_below_confidence
            && (!threshold.is_finite() || !(0.0..=1.0).contains(&threshold))
        {
            return Err(DecisionApiError::InvalidEscalationThreshold);
        }

        let resolved_temperature = mode
            .resolve_temperature(temperature)
            .map_err(DecisionApiError::CodecFailed)?;

        let branches = decision_api
            .prompt_encoder
            .encode_decision_branches(&state, &questions, mode)
            .map_err(DecisionApiError::CodecFailed)?;

        let mut executed_branches = Vec::with_capacity(branches.len());
        let mut branch_iter = branches.into_iter();
        for seed_branch in branch_iter.by_ref().take(1) {
            executed_branches.push(decision_api.execute_branch(seed_branch).await?);
        }
        let (criterion_seed_branches, follower_branches): (
            Vec<DecisionPromptBranch>,
            Vec<DecisionPromptBranch>,
        ) = branch_iter.partition(
            |DecisionPromptBranch {
                 explicit_snapshot_prefix_token_counts,
                 ..
             }| !explicit_snapshot_prefix_token_counts.is_empty(),
        );
        let criterion_seeded = future::try_join_all(
            criterion_seed_branches
                .into_iter()
                .map(|branch| decision_api.execute_branch(branch)),
        )
        .await;
        executed_branches.extend(criterion_seeded?);
        let followers = future::try_join_all(
            follower_branches
                .into_iter()
                .map(|branch| decision_api.execute_branch(branch)),
        )
        .await;
        executed_branches.extend(followers?);

        future::ready(decision_api.aggregate_question_results(
            &questions,
            &executed_branches,
            resolved_temperature,
        ))
        .and_then(|results| async move {
            let decisions = future::try_join_all(results.into_iter().zip(&questions).map(
                |(decision, question)| {
                    let api = Arc::clone(&decision_api);
                    let state_ref = &state;
                    async move {
                        let (escalation, escalation_error) = match escalate_below_confidence {
                            Some(threshold) if decision.confidence < threshold => {
                                match api.escalate_question(state_ref, question).await? {
                                    EscalationOutcome::Completed(result) => (Some(result), None),
                                    EscalationOutcome::Failed(error) => (None, Some(error)),
                                }
                            }
                            Some(_) | None => (None, None),
                        };
                        Ok::<DecisionQuestionResponse, ApiError<TBackend, TCompiler>>(
                            DecisionQuestionResponse {
                                decision,
                                escalation,
                                escalation_error,
                            },
                        )
                    }
                },
            ))
            .await?;

            Ok(Json(SystemOneResponse {
                model,
                mode,
                temperature: resolved_temperature,
                decisions,
            }))
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use tokio::sync::oneshot;

    use mist_admission_controller::admission_controller_error::AdmissionControllerError;
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_continuous_batching_engine::generated_token::GeneratedToken;
    use mist_continuous_batching_engine::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
    use mist_continuous_batching_engine::generation_failure::GenerationFailure;
    use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
    use mist_decision_codec::option_label_entry::OptionLabelEntry;
    use mist_generation_over_engine_client::decoded_output::DecodedOutput;
    use mist_generation_over_engine_client::generation_gateway_error::GenerationGatewayError;
    use mist_incremental_text_decoder::decoded_token::DecodedToken;
    use mist_incremental_text_decoder::incremental_text_decoder_error::IncrementalTextDecoderError;
    use mist_token_sampler::finite_logits_error::FiniteLogitsError;

    use crate::decision_api::DecodedThinkingOutput;
    use crate::decision_api::EscalationOutcome;
    use crate::decision_api::PassOneResolution;
    use crate::decision_api::build_closing_prompt_token_ids;
    use crate::decision_api::closing_escalation_outcome;
    use crate::decision_api::decode_thinking_output;
    use crate::decision_api::escalation_gateway_outcome;
    use crate::decision_api::resolve_pass_one_output;
    use crate::decision_api_error::DecisionApiError;
    use crate::decision_escalation_failure::DecisionEscalationFailure;
    use crate::decision_escalation_result::DecisionEscalationResult;

    fn sample_entries() -> Vec<OptionLabelEntry> {
        vec![
            OptionLabelEntry {
                label: "A".to_owned(),
                primary_token_id: 65,
                leading_space_token_id: Some(165),
            },
            OptionLabelEntry {
                label: "B".to_owned(),
                primary_token_id: 66,
                leading_space_token_id: None,
            },
        ]
    }

    #[test]
    fn closing_escalation_outcome_matches_primary_leading_space_empty_and_unexpected_tokens() {
        let entries = sample_entries();
        let options = vec!["Ignore".to_owned(), "Investigate".to_owned()];

        let primary = closing_escalation_outcome(
            &entries,
            &options,
            &[GeneratedToken {
                token_id: 66,
                log_probabilities: GeneratedTokenLogProbabilities::Omitted,
            }],
            "thought".to_owned(),
        );
        assert_eq!(
            primary,
            EscalationOutcome::Completed(DecisionEscalationResult {
                selected_option_index: 1,
                selected_option: "Investigate".to_owned(),
                reasoning: "thought".to_owned(),
            })
        );

        let leading_space = closing_escalation_outcome(
            &entries,
            &options,
            &[GeneratedToken {
                token_id: 165,
                log_probabilities: GeneratedTokenLogProbabilities::Omitted,
            }],
            "space".to_owned(),
        );
        assert_eq!(
            leading_space,
            EscalationOutcome::Completed(DecisionEscalationResult {
                selected_option_index: 0,
                selected_option: "Ignore".to_owned(),
                reasoning: "space".to_owned(),
            })
        );

        let empty = closing_escalation_outcome(&entries, &options, &[], "empty".to_owned());
        assert_eq!(
            empty,
            EscalationOutcome::Failed(DecisionEscalationFailure::empty_closing_output())
        );

        let unexpected = closing_escalation_outcome(
            &entries,
            &options,
            &[GeneratedToken {
                token_id: 999,
                log_probabilities: GeneratedTokenLogProbabilities::Omitted,
            }],
            "bad".to_owned(),
        );
        assert_eq!(
            unexpected,
            EscalationOutcome::Failed(DecisionEscalationFailure::unexpected_closing_token(999))
        );
    }

    #[test]
    fn escalation_gateway_outcome_propagates_fatal_errors_and_preserves_recoverable_failures() {
        let (sender, receiver) = oneshot::channel::<()>();
        drop(sender);
        let stopped_error = GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::EngineStoppedDuringGeneration(
            receiver.blocking_recv().unwrap_err(),
        );
        assert!(matches!(
            escalation_gateway_outcome(stopped_error, true),
            Err(DecisionApiError::GenerationFailed(_))
        ));

        let bad_request_pass_one = GenerationGatewayError::<
            ReferenceBackend,
            Infallible,
            Infallible,
        >::PromptTokenIdUnassigned {
            token_id: 7,
        };
        assert!(matches!(
            escalation_gateway_outcome(bad_request_pass_one, false),
            Err(DecisionApiError::GenerationFailed(_))
        ));

        let bad_request_closing = GenerationGatewayError::<
            ReferenceBackend,
            Infallible,
            Infallible,
        >::PromptTokenIdUnassigned {
            token_id: 7,
        };
        assert!(matches!(
            escalation_gateway_outcome(bad_request_closing, true),
            Ok(EscalationOutcome::Failed(DecisionEscalationFailure {
                kind: "prompt_token_id_unassigned",
                ..
            }))
        ));

        let over_capacity_error =
            GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::SubmissionRejected(
                InferenceEngineError::SubmissionRejected(
                    AdmissionControllerError::QueueOverCapacityBatchRows,
                ),
            );
        assert!(matches!(
            escalation_gateway_outcome(over_capacity_error, true),
            Err(DecisionApiError::GenerationFailed(_))
        ));

        let non_decodable_error =
            GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::OutputNotDecodable(
                IncrementalTextDecoderError::UnassignedTokenId { token_id: 999 },
            );
        assert!(matches!(
            escalation_gateway_outcome(non_decodable_error, false),
            Ok(EscalationOutcome::Failed(DecisionEscalationFailure {
                kind: "output_not_decodable",
                ..
            }))
        ));

        let internal_failure =
            GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::GenerationFailed {
                failure: GenerationFailure::Sampling(FiniteLogitsError::EmptyLogits),
            };
        assert!(matches!(
            escalation_gateway_outcome(internal_failure, false),
            Ok(EscalationOutcome::Failed(DecisionEscalationFailure {
                kind: "generation_failed",
                ..
            }))
        ));
    }

    #[test]
    fn build_closing_prompt_appends_thinking_end_only_when_missing() {
        let without_think_end = build_closing_prompt_token_ids(
            vec![1, 2],
            &[GeneratedToken {
                token_id: 10,
                log_probabilities: GeneratedTokenLogProbabilities::Omitted,
            }],
            260,
            false,
        );
        assert_eq!(without_think_end, vec![1, 2, 10, 260]);

        let with_think_end = build_closing_prompt_token_ids(
            vec![1, 2],
            &[
                GeneratedToken {
                    token_id: 10,
                    log_probabilities: GeneratedTokenLogProbabilities::Omitted,
                },
                GeneratedToken {
                    token_id: 260,
                    log_probabilities: GeneratedTokenLogProbabilities::Omitted,
                },
            ],
            260,
            true,
        );
        assert_eq!(with_think_end, vec![1, 2, 10, 260]);
    }

    #[test]
    fn resolve_pass_one_output_distinguishes_valid_truncated_and_invalid_content() {
        let entries = sample_entries();
        let options = vec!["Ignore".to_owned(), "Investigate".to_owned()];

        assert_eq!(
            resolve_pass_one_output(
                &entries,
                &options,
                DecodedThinkingOutput {
                    reasoning: "done".to_owned(),
                    content: " B ".to_owned(),
                    saw_thinking_end: true,
                },
            ),
            PassOneResolution::Resolved(EscalationOutcome::Completed(DecisionEscalationResult {
                selected_option_index: 1,
                selected_option: "Investigate".to_owned(),
                reasoning: "done".to_owned(),
            }))
        );

        assert_eq!(
            resolve_pass_one_output(
                &entries,
                &options,
                DecodedThinkingOutput {
                    reasoning: "thinking".to_owned(),
                    content: "   ".to_owned(),
                    saw_thinking_end: false,
                },
            ),
            PassOneResolution::NeedsClosingPass {
                reasoning: "thinking".to_owned(),
                saw_thinking_end: false,
            }
        );

        assert_eq!(
            resolve_pass_one_output(
                &entries,
                &options,
                DecodedThinkingOutput {
                    reasoning: "finished thought".to_owned(),
                    content: String::new(),
                    saw_thinking_end: true,
                },
            ),
            PassOneResolution::NeedsClosingPass {
                reasoning: "finished thought".to_owned(),
                saw_thinking_end: true,
            }
        );

        assert_eq!(
            resolve_pass_one_output(
                &entries,
                &options,
                DecodedThinkingOutput {
                    reasoning: "thinking".to_owned(),
                    content: "Z".to_owned(),
                    saw_thinking_end: true,
                },
            ),
            PassOneResolution::Resolved(EscalationOutcome::Failed(
                DecisionEscalationFailure::invalid_option_label("Z"),
            ))
        );
    }

    #[test]
    fn decode_thinking_output_routes_tokens_and_trailing_text_around_thinking_end() {
        let with_trailing_reasoning = decode_thinking_output(
            260,
            DecodedOutput {
                tokens: vec![DecodedToken::Text {
                    completed_text: "plan".to_owned(),
                }],
                trailing_text: Some("...".to_owned()),
            },
        );
        assert_eq!(
            with_trailing_reasoning,
            DecodedThinkingOutput {
                reasoning: "plan...".to_owned(),
                content: String::new(),
                saw_thinking_end: false,
            }
        );

        let with_trailing_content = decode_thinking_output(
            260,
            DecodedOutput {
                tokens: vec![
                    DecodedToken::Text {
                        completed_text: "plan".to_owned(),
                    },
                    DecodedToken::Control { token_id: 260 },
                ],
                trailing_text: Some("B".to_owned()),
            },
        );
        assert_eq!(
            with_trailing_content,
            DecodedThinkingOutput {
                reasoning: "plan".to_owned(),
                content: "B".to_owned(),
                saw_thinking_end: true,
            }
        );
    }
}
