use std::collections::BTreeMap;
use std::iter;

use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_chat_prompt_qwen3_5::qwen3_5_chat_prompt_renderer::Qwen3_5ChatPromptRenderer;
use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_progress::DecisionProgress;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::option_score::OptionScore;
use mist_decision::question_scores::QuestionScores;
use mist_decision::rendered_round::RenderedRound;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decision_rows::whole_decision_row::WholeDecisionRow;
use mist_decision_rows::whole_decision_row_readout::WholeDecisionRowReadout;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::openjev_calibration::OpenJevCalibration;
use crate::openjev_chunk_scores::OpenJevChunkScores;
use crate::openjev_chunk_winner::OpenJevChunkWinner;
use crate::openjev_error::OpenJevError;
use crate::openjev_label::OpenJevLabel;
use crate::openjev_option::OpenJevOption;
use crate::openjev_pending_round::OpenJevPendingRound;
use crate::openjev_row::OpenJevRow;
use crate::openjev_row_outcome::OpenJevRowOutcome;
use crate::openjev_row_purpose::OpenJevRowPurpose;

pub struct OpenJevDecisionCodec {
    labels: Vec<OpenJevLabel>,
    calibration: OpenJevCalibration,
    tokenizer: ModelTokenizer,
}

impl OpenJevDecisionCodec {
    /// # Errors
    ///
    /// Returns the [`OpenJevError`] of option letters that do not encode to distinct single tokens.
    pub fn new(
        tokenizer: ModelTokenizer,
        calibration: OpenJevCalibration,
    ) -> Result<Self, OpenJevError> {
        OpenJevLabel::every_label(&tokenizer).map(|labels| Self {
            labels,
            calibration,
            tokenizer,
        })
    }

    fn chunk_scores(option_indices: &[usize], scaled_logits: &[f64]) -> OpenJevChunkScores {
        let OpenJevChunkWinner {
            option_index: winner_option_index,
            scaled_logit: winner_scaled_logit,
        } = option_indices.iter().zip(scaled_logits).fold(
            OpenJevChunkWinner {
                option_index: 0,
                scaled_logit: f64::NEG_INFINITY,
            },
            |winner, (&option_index, &scaled_logit)| {
                if scaled_logit > winner.scaled_logit {
                    OpenJevChunkWinner {
                        option_index,
                        scaled_logit,
                    }
                } else {
                    winner
                }
            },
        );

        OpenJevChunkScores {
            option_indices: option_indices.to_vec(),
            winner_option_index,
            scores_relative_to_winner: scaled_logits
                .iter()
                .map(|scaled_logit| scaled_logit - winner_scaled_logit)
                .collect(),
        }
    }

    fn composed_scores(
        question_name: &str,
        chunk_scores: &[OpenJevChunkScores],
        winner_scaled_logits: &[f64],
    ) -> Result<QuestionScores, OpenJevError> {
        QuestionScores::from_scores(
            question_name.to_owned(),
            &chunk_scores
                .iter()
                .zip(winner_scaled_logits)
                .flat_map(
                    |(
                        OpenJevChunkScores {
                            scores_relative_to_winner,
                            ..
                        },
                        winner_scaled_logit,
                    )| {
                        scores_relative_to_winner
                            .iter()
                            .map(move |relative_score| winner_scaled_logit + relative_score)
                    },
                )
                .collect::<Vec<f64>>(),
        )
        .map_err(OpenJevError::QuestionScoresInvalid)
    }

    fn first_round_rows(
        &self,
        question_index: usize,
        DecisionQuestion { name, kind, .. }: &DecisionQuestion,
    ) -> Result<Vec<OpenJevRow>, OpenJevError> {
        let option_count = Self::question_options(kind).len();
        let min_option_count = match kind {
            DecisionQuestionKind::Choice { .. } => 1,
            DecisionQuestionKind::Score { .. } | DecisionQuestionKind::YesOrNo { .. } => 2,
        };

        if option_count < min_option_count {
            return Err(OpenJevError::OptionCountBelowMinimum {
                question_name: name.clone(),
                option_count,
                min_option_count,
            });
        }

        let label_count = self.labels.len();
        let chunk_count = option_count.div_ceil(label_count);
        let chunk_size = option_count.div_ceil(chunk_count);
        let purpose = if chunk_count == 1 {
            OpenJevRowPurpose::WholeQuestion
        } else {
            OpenJevRowPurpose::Chunk
        };

        Ok((0..option_count)
            .collect::<Vec<usize>>()
            .chunks(chunk_size)
            .map(|option_indices| OpenJevRow {
                question_index,
                option_indices: option_indices.to_vec(),
                purpose: purpose.clone(),
            })
            .collect())
    }

    fn progress(
        &self,
        request: &DecisionRequest,
        scored_questions: BTreeMap<usize, QuestionScores>,
        outcomes: Vec<OpenJevRowOutcome>,
    ) -> Result<DecisionProgress<OpenJevPendingRound>, OpenJevError> {
        let mut scored_questions = scored_questions;
        let mut chunked_questions: BTreeMap<usize, Vec<OpenJevChunkScores>> = BTreeMap::new();

        for outcome in outcomes {
            match outcome {
                OpenJevRowOutcome::QuestionScored {
                    question_index,
                    question_scores,
                } => {
                    scored_questions.insert(question_index, question_scores);
                }
                OpenJevRowOutcome::ChunkScored {
                    question_index,
                    chunk_scores,
                } => chunked_questions
                    .entry(question_index)
                    .or_default()
                    .push(chunk_scores),
            }
        }

        if chunked_questions.is_empty() {
            return Ok(DecisionProgress::Completed {
                question_scores: scored_questions.into_values().collect(),
            });
        }

        self.rendered_rows(
            request,
            chunked_questions
                .into_iter()
                .map(|(question_index, chunk_scores)| OpenJevRow {
                    question_index,
                    option_indices: chunk_scores
                        .iter()
                        .map(
                            |&OpenJevChunkScores {
                                 winner_option_index,
                                 ..
                             }| winner_option_index,
                        )
                        .collect(),
                    purpose: OpenJevRowPurpose::ChunkWinners { chunk_scores },
                })
                .collect(),
            scored_questions,
        )
        .map(|next_round| DecisionProgress::Continued { next_round })
    }

    fn question_options(kind: &DecisionQuestionKind) -> Vec<OpenJevOption> {
        match kind {
            DecisionQuestionKind::Choice { options } => options
                .iter()
                .map(|ChoiceOption { key, description }| OpenJevOption {
                    key: key.clone(),
                    description: description.as_ref().map_or_else(String::new, Clone::clone),
                })
                .collect(),
            DecisionQuestionKind::Score { levels } => levels
                .iter()
                .enumerate()
                .map(|(level_index, level)| OpenJevOption {
                    key: level_index.to_string(),
                    description: level.clone(),
                })
                .collect(),
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => vec![
                OpenJevOption {
                    key: "yes".to_owned(),
                    description: Self::yes_or_no_description(
                        yes_description.as_deref(),
                        "The statement is true.",
                    ),
                },
                OpenJevOption {
                    key: "no".to_owned(),
                    description: Self::yes_or_no_description(
                        no_description.as_deref(),
                        "The statement is false.",
                    ),
                },
            ],
        }
    }

    fn question_row(
        &self,
        state: &str,
        DecisionQuestion {
            instructions, kind, ..
        }: &DecisionQuestion,
        option_indices: &[usize],
    ) -> Result<WholeDecisionRow, OpenJevError> {
        let options = Self::question_options(kind);
        let question = match kind {
            DecisionQuestionKind::Score { .. } => {
                format!("{instructions} Rate along the ordered levels below (lowest first).")
            }
            DecisionQuestionKind::Choice { .. } | DecisionQuestionKind::YesOrNo { .. } => {
                instructions.clone()
            }
        };

        option_indices
            .iter()
            .zip(&self.labels)
            .map(|(&option_index, OpenJevLabel { letter, .. })| {
                options
                    .get(option_index)
                    .ok_or(OpenJevError::OptionIndexOutsideQuestion { option_index })
                    .map(|OpenJevOption { key, description }| {
                        format!("[{letter}] {key}: {description}")
                    })
            })
            .collect::<Result<Vec<String>, OpenJevError>>()
            .and_then(|option_lines| {
                Qwen3_5ChatPromptRenderer
                    .render_with_generation_prompt(
                        &[ChatMessage::User {
                            content: format!(
                                "State:\n{state}\n\nQuestion: {question}\nOptions:\n{}\n\nAnswer with the letter of the best option only.",
                                option_lines.join("\n")
                            ),
                        }],
                        &[],
                        ThinkingMode::Disabled,
                    )
                    .map_err(OpenJevError::PromptNotRenderable)
            })
            .and_then(|prompt| {
                prompt
                    .encode(&self.tokenizer)
                    .map_err(OpenJevError::PromptNotEncodable)
            })
            .map(|token_ids| WholeDecisionRow {
                shareable_token_count: token_ids.len().saturating_sub(1),
                token_ids,
                readout: WholeDecisionRowReadout::LastTokenLogits,
            })
    }

    fn rendered_rows(
        &self,
        DecisionRequest { state, questions }: &DecisionRequest,
        rows: Vec<OpenJevRow>,
        scored_questions: BTreeMap<usize, QuestionScores>,
    ) -> Result<RenderedRound<OpenJevPendingRound>, OpenJevError> {
        rows.iter()
            .map(
                |OpenJevRow {
                     question_index,
                     option_indices,
                     ..
                 }| {
                    questions
                        .get(*question_index)
                        .ok_or(OpenJevError::QuestionIndexOutsideRequest {
                            question_index: *question_index,
                        })
                        .and_then(|question| self.question_row(state, question, option_indices))
                },
            )
            .collect::<Result<Vec<WholeDecisionRow>, OpenJevError>>()
            .and_then(|whole_rows| {
                let mut whole_rows = whole_rows.into_iter();

                whole_rows
                    .next()
                    .ok_or(OpenJevError::RowsEmpty)
                    .map(|first_row| RenderedRound {
                        rows_request: DecisionRowsRequest::sharing_common_prefix(
                            first_row,
                            whole_rows.collect(),
                        ),
                        pending_round: OpenJevPendingRound {
                            rows,
                            scored_questions,
                        },
                    })
            })
    }

    fn row_outcome(
        &self,
        DecisionRequest { questions, .. }: &DecisionRequest,
        OpenJevRow {
            question_index,
            option_indices,
            purpose,
        }: &OpenJevRow,
        DecisionRowReadoutVectors { vectors }: &DecisionRowReadoutVectors,
    ) -> Result<OpenJevRowOutcome, OpenJevError> {
        let question_index = *question_index;

        questions
            .get(question_index)
            .ok_or(OpenJevError::QuestionIndexOutsideRequest { question_index })
            .and_then(|question| {
                vectors
                    .first()
                    .ok_or(OpenJevError::LogitsVectorMissing {
                        readout_vector_count: vectors.len(),
                    })
                    .and_then(|logits| {
                        self.temperature_scaled_label_logits(logits, option_indices.len())
                    })
                    .and_then(|scaled_logits| match purpose {
                        OpenJevRowPurpose::WholeQuestion => self
                            .whole_question_scores(question, &scaled_logits)
                            .map(|question_scores| OpenJevRowOutcome::QuestionScored {
                                question_index,
                                question_scores,
                            }),
                        OpenJevRowPurpose::Chunk => {
                            QuestionScores::ensure_finite_scores(&question.name, &scaled_logits)
                                .map_err(OpenJevError::QuestionScoresInvalid)
                                .map(|()| OpenJevRowOutcome::ChunkScored {
                                    question_index,
                                    chunk_scores: Self::chunk_scores(
                                        option_indices,
                                        &scaled_logits,
                                    ),
                                })
                        }
                        OpenJevRowPurpose::ChunkWinners { chunk_scores } => {
                            Self::composed_scores(&question.name, chunk_scores, &scaled_logits).map(
                                |question_scores| OpenJevRowOutcome::QuestionScored {
                                    question_index,
                                    question_scores,
                                },
                            )
                        }
                    })
            })
    }

    fn temperature_scaled_label_logits(
        &self,
        logits: &[f64],
        option_count: usize,
    ) -> Result<Vec<f64>, OpenJevError> {
        self.labels
            .iter()
            .take(option_count)
            .map(|&OpenJevLabel { token_id, .. }| {
                usize::try_from(token_id)
                    .map_err(OpenJevError::LabelTokenIdExceedsUsize)
                    .and_then(|logit_index| {
                        logits
                            .get(logit_index)
                            .ok_or(OpenJevError::LabelLogitMissing { token_id })
                    })
                    .map(|logit| logit / self.calibration.readout_temperature)
            })
            .collect()
    }

    fn whole_question_scores(
        &self,
        DecisionQuestion { name, kind, .. }: &DecisionQuestion,
        scaled_logits: &[f64],
    ) -> Result<QuestionScores, OpenJevError> {
        match kind {
            DecisionQuestionKind::YesOrNo { .. } => self.yes_or_no_scores(name, scaled_logits),
            DecisionQuestionKind::Choice { .. } | DecisionQuestionKind::Score { .. } => {
                QuestionScores::from_scores(name.clone(), scaled_logits)
                    .map_err(OpenJevError::QuestionScoresInvalid)
            }
        }
    }

    fn yes_or_no_description(description: Option<&str>, unstated_description: &str) -> String {
        match description {
            Some(description) if !description.is_empty() => description.to_owned(),
            Some(_) | None => unstated_description.to_owned(),
        }
    }

    fn yes_or_no_scores(
        &self,
        question_name: &str,
        yes_and_no_scaled_logits: &[f64],
    ) -> Result<QuestionScores, OpenJevError> {
        let OpenJevCalibration {
            yes_or_no_slope,
            yes_or_no_bias,
            min_yes_or_no_probability,
            ..
        } = self.calibration;

        QuestionScores::from_scores(question_name.to_owned(), yes_and_no_scaled_logits)
            .and_then(|QuestionScores { option_scores, .. }| {
                let no_and_calibrated_yes_logits: Vec<f64> = iter::once(0.0)
                    .chain(option_scores.iter().take(1).map(
                        |&OptionScore {
                             probability: yes_probability,
                             ..
                         }| {
                            let clamped_yes_probability = yes_probability
                                .clamp(min_yes_or_no_probability, 1.0 - min_yes_or_no_probability);

                            (clamped_yes_probability / (1.0 - clamped_yes_probability)).ln()
                                / yes_or_no_slope
                                + yes_or_no_bias
                        },
                    ))
                    .collect();

                QuestionScores::from_scores(question_name.to_owned(), &no_and_calibrated_yes_logits)
            })
            .map_err(OpenJevError::QuestionScoresInvalid)
    }
}

impl DecisionCodec for OpenJevDecisionCodec {
    type PendingRound = OpenJevPendingRound;
    type Error = OpenJevError;

    fn advance(
        &self,
        request: &DecisionRequest,
        OpenJevPendingRound {
            rows,
            scored_questions,
        }: &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, Self::Error> {
        if row_readout_vectors.len() != rows.len() {
            return Err(OpenJevError::RowReadoutCountMismatch {
                row_readout_count: row_readout_vectors.len(),
                row_count: rows.len(),
            });
        }

        rows.iter()
            .zip(row_readout_vectors)
            .map(|(row, row_readout)| self.row_outcome(request, row, row_readout))
            .collect::<Result<Vec<OpenJevRowOutcome>, OpenJevError>>()
            .and_then(|outcomes| self.progress(request, scored_questions.clone(), outcomes))
    }

    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error> {
        request
            .validated_questions()
            .map_err(OpenJevError::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                iter::once(first)
                    .chain(later)
                    .zip(0_usize..)
                    .map(|(question, question_index)| {
                        self.first_round_rows(question_index, question)
                    })
                    .collect::<Result<Vec<Vec<OpenJevRow>>, OpenJevError>>()
            })
            .and_then(|rows| {
                self.rendered_rows(
                    request,
                    rows.into_iter().flatten().collect(),
                    BTreeMap::new(),
                )
            })
    }
}
