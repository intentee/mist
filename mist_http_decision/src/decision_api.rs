use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::FromRequest;
use axum::extract::Request;
use axum::extract::State;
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
use mist_generation_over_engine_client::completed_generation::CompletedGeneration;
use mist_generation_over_engine_client::decoded_output::DecodedOutput;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_generation_over_engine_client::generation_specification::GenerationSpecification;
use mist_generation_over_engine_client::output_format::OutputFormat;
use mist_generation_over_engine_client::token_sampling::TokenSampling;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_logit::TokenLogit;

use crate::decision_api_error::DecisionApiError;
use crate::decision_escalation_result::DecisionEscalationResult;
use crate::decision_question_response::DecisionQuestionResponse;
use crate::systemone_request::SystemOneRequest;
use crate::systemone_response::SystemOneResponse;

type ApiError<TBackend, TCompiler> = DecisionApiError<
    TBackend,
    <TCompiler as TokenConstraintCompiler>::Error,
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error,
>;

struct ExecutedBranch {
    question_index: usize,
    displayed_option_indices: Vec<usize>,
    token_logits: Vec<TokenLogit>,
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

    async fn escalate_question(
        &self,
        state: &str,
        question: &DecisionQuestionInput,
    ) -> Result<DecisionEscalationResult, ApiError<TBackend, TCompiler>> {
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
            let CompletedGeneration {
                output_tokens,
                ending,
                validation_outcome,
                ..
            } = self
                .generation_gateway
                .generate(GenerationSpecification {
                    prompt_token_ids,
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
                .map_err(DecisionApiError::GenerationFailed)?;
            self.generation_gateway
                .decode_output(&output_tokens, validation_outcome, &ending)
                .map_err(DecisionApiError::GenerationFailed)
                .and_then(
                    |DecodedOutput {
                         tokens,
                         trailing_text,
                     }| {
                        let mut reasoning = String::new();
                        let mut content = String::new();
                        let mut in_content = false;
                        for token in tokens {
                            match token {
                                DecodedToken::Control { token_id } => {
                                    in_content |= token_id == self.thinking_end_token_id;
                                }
                                DecodedToken::Text { completed_text } => {
                                    Self::append_decoded_segment(
                                        in_content,
                                        &mut reasoning,
                                        &mut content,
                                        &completed_text,
                                    );
                                }
                            }
                        }
                        if let Some(trailing) = trailing_text {
                            Self::append_decoded_segment(
                                in_content,
                                &mut reasoning,
                                &mut content,
                                &trailing,
                            );
                        }
                        let label = content.trim();
                        let selected_option_index = self
                            .prompt_encoder
                            .label_table
                            .index_of_label(question.options.len(), label)
                            .ok_or_else(|| DecisionApiError::EscalatedOptionLabelInvalid {
                                label: label.to_owned(),
                            })?;
                        let selected_option = question
                            .options
                            .get(selected_option_index)
                            .cloned()
                            .unwrap_or_default();
                        Ok(DecisionEscalationResult {
                            selected_option_index,
                            selected_option,
                            reasoning,
                        })
                    },
                )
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
                        let escalation = match escalate_below_confidence {
                            Some(threshold) if decision.confidence < threshold => {
                                Some(api.escalate_question(state_ref, question).await?)
                            }
                            Some(_) | None => None,
                        };
                        Ok::<DecisionQuestionResponse, ApiError<TBackend, TCompiler>>(
                            DecisionQuestionResponse {
                                decision,
                                escalation,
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
