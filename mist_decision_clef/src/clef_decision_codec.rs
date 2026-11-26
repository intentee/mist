use std::iter;
use std::path::Path;
use std::path::PathBuf;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_progress::DecisionProgress;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::question_scores::QuestionScores;
use mist_decision::rendered_round::RenderedRound;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decision_rows::whole_decision_row::WholeDecisionRow;
use mist_decision_rows::whole_decision_row_readout::WholeDecisionRowReadout;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::clef_error::ClefError;
use crate::clef_joint_head::ClefJointHead;
use crate::clef_model_variant::ClefModelVariant;
use crate::clef_option_payload::ClefOptionPayload;
use crate::clef_output_embeddings::ClefOutputEmbeddings;
use crate::clef_pending_round::ClefPendingRound;
use crate::clef_prompt_markers::ClefPromptMarkers;
use crate::clef_prompt_piece::ClefPromptPiece;
use crate::clef_question_kind::ClefQuestionKind;
use crate::clef_question_pieces::ClefQuestionPieces;
use crate::clef_question_spans::ClefQuestionSpans;
use crate::clef_rendered_option::ClefRenderedOption;
use crate::request_ordered_logit::RequestOrderedLogit;
use crate::token_span::TokenSpan;

pub struct ClefDecisionCodec {
    head: ClefJointHead,
    output_embeddings: ClefOutputEmbeddings,
    markers: ClefPromptMarkers,
    tokenizer: ModelTokenizer,
}

impl ClefDecisionCodec {
    /// # Errors
    ///
    /// Returns [`ClefError::MarkerNotInVocabulary`] when the tokenizer lacks a chat marker of the Clef prompt.
    pub fn new(
        tokenizer: ModelTokenizer,
        head: ClefJointHead,
        output_embeddings: ClefOutputEmbeddings,
    ) -> Result<Self, ClefError> {
        ClefPromptMarkers::from_tokenizer(&tokenizer).map(|markers| Self {
            head,
            output_embeddings,
            markers,
            tokenizer,
        })
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of a tokenizer that cannot be opened or lacks a chat marker, or of a joint head or output embeddings that cannot be read from the checkpoint files.
    pub fn read(
        variant: &dyn ClefModelVariant,
        backbone_shard_paths: &[PathBuf],
        head_shard_paths: &[PathBuf],
        tokenizer_path: &Path,
    ) -> Result<Self, ClefError> {
        ModelTokenizer::open(tokenizer_path)
            .map_err(ClefError::TokenizerNotOpenable)
            .and_then(|tokenizer| {
                ClefJointHead::read(head_shard_paths, *variant.head_layout()).and_then(|head| {
                    ClefOutputEmbeddings::read(
                        variant.backbone_architecture(),
                        backbone_shard_paths,
                    )
                    .and_then(|output_embeddings| Self::new(tokenizer, head, output_embeddings))
                })
            })
    }

    fn pending_round_of(
        prompt_pieces: &[&ClefPromptPiece],
        encoded_pieces: Vec<Vec<u32>>,
        questions: &[ClefQuestionPieces],
    ) -> Result<ClefPendingRound, ClefError> {
        let mut token_ids = Vec::new();
        let mut instruction_spans = Vec::new();
        let mut option_spans = Vec::new();

        for (piece, piece_token_ids) in prompt_pieces.iter().zip(encoded_pieces) {
            let start = token_ids.len();

            token_ids.extend(piece_token_ids);

            let span = TokenSpan {
                start,
                end: token_ids.len(),
            };

            match piece {
                ClefPromptPiece::Instructions(_) => instruction_spans.push(span),
                ClefPromptPiece::OptionPayload(_) => option_spans.push(span),
                ClefPromptPiece::Marker(_) | ClefPromptPiece::Text(_) => {}
            }
        }

        let mut option_span_iterator = option_spans.into_iter();

        questions
            .iter()
            .zip(instruction_spans)
            .map(
                |(
                    ClefQuestionPieces {
                        name,
                        kind,
                        option_request_indices,
                        ..
                    },
                    question_span,
                )| {
                    if question_span.start == question_span.end {
                        return Err(ClefError::QuestionSpanEmpty {
                            question_name: name.clone(),
                        });
                    }

                    Ok(ClefQuestionSpans {
                        kind: *kind,
                        question_span,
                        option_spans: option_span_iterator
                            .by_ref()
                            .take(option_request_indices.len())
                            .collect(),
                        option_request_indices: option_request_indices.clone(),
                    })
                },
            )
            .collect::<Result<Vec<ClefQuestionSpans>, ClefError>>()
            .map(|questions| ClefPendingRound {
                token_ids,
                questions,
            })
    }

    const fn question_kind(kind: &DecisionQuestionKind) -> ClefQuestionKind {
        match kind {
            DecisionQuestionKind::YesOrNo { .. } => ClefQuestionKind::YesOrNo,
            DecisionQuestionKind::Choice { .. } => ClefQuestionKind::Choice,
            DecisionQuestionKind::Score { .. } => ClefQuestionKind::Score,
        }
    }

    fn question_pieces(
        DecisionQuestion {
            name,
            instructions,
            kind,
        }: &DecisionQuestion,
        field_number: usize,
    ) -> Result<ClefQuestionPieces, ClefError> {
        let question_kind = Self::question_kind(kind);
        let rendered_options = Self::rendered_options(kind);

        rendered_options
            .iter()
            .map(
                |ClefRenderedOption {
                     option_id,
                     description,
                     ..
                 }| {
                    serde_json::to_string(&ClefOptionPayload {
                        description: description.as_deref(),
                        option_id,
                    })
                    .map_err(ClefError::OptionNotSerializable)
                },
            )
            .collect::<Result<Vec<String>, ClefError>>()
            .map(|payloads| ClefQuestionPieces {
                name: name.clone(),
                kind: question_kind,
                pieces: [
                    ClefPromptPiece::Text(format!(
                        "\nFIELD {field_number}\nID: {name}\nTYPE: {}\nINSTRUCTION: ",
                        question_kind.type_name()
                    )),
                    ClefPromptPiece::Instructions(if instructions.is_empty() {
                        name.clone()
                    } else {
                        instructions.clone()
                    }),
                    ClefPromptPiece::Text("\nALLOWED OPTIONS:\n".to_owned()),
                ]
                .into_iter()
                .chain(
                    payloads
                        .into_iter()
                        .zip(1_usize..)
                        .flat_map(|(payload, option_number)| {
                            [
                                ClefPromptPiece::Text(format!("OPTION {option_number}: ")),
                                ClefPromptPiece::OptionPayload(payload),
                                ClefPromptPiece::Text("\n".to_owned()),
                            ]
                        }),
                )
                .chain([ClefPromptPiece::Text("END FIELD\n".to_owned())])
                .collect(),
                option_request_indices: rendered_options
                    .iter()
                    .map(|&ClefRenderedOption { request_index, .. }| request_index)
                    .collect(),
            })
    }

    fn rendered_options(kind: &DecisionQuestionKind) -> Vec<ClefRenderedOption> {
        match kind {
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => vec![
                ClefRenderedOption {
                    option_id: "true".to_owned(),
                    description: Some(yes_description.as_ref().map_or_else(
                        || "The proposition is true or the answer is yes.".to_owned(),
                        Clone::clone,
                    )),
                    request_index: 1,
                },
                ClefRenderedOption {
                    option_id: "false".to_owned(),
                    description: Some(no_description.as_ref().map_or_else(
                        || "The proposition is false or the answer is no.".to_owned(),
                        Clone::clone,
                    )),
                    request_index: 0,
                },
            ],
            DecisionQuestionKind::Choice { options } => {
                let mut rendered_options: Vec<ClefRenderedOption> = options
                    .iter()
                    .enumerate()
                    .map(
                        |(request_index, ChoiceOption { key, description })| ClefRenderedOption {
                            option_id: key.clone(),
                            description: description.clone(),
                            request_index,
                        },
                    )
                    .collect();

                rendered_options.sort_by(
                    |ClefRenderedOption {
                         option_id: left, ..
                     },
                     ClefRenderedOption {
                         option_id: right, ..
                     }| left.cmp(right),
                );

                rendered_options
            }
            DecisionQuestionKind::Score { levels } => levels
                .iter()
                .enumerate()
                .map(|(request_index, level)| ClefRenderedOption {
                    option_id: request_index.to_string(),
                    description: Some(level.clone()),
                    request_index,
                })
                .collect(),
        }
    }

    fn rendered_round(
        &self,
        state: &str,
        questions: &[ClefQuestionPieces],
    ) -> Result<RenderedRound<ClefPendingRound>, ClefError> {
        let ClefPromptMarkers {
            message_start,
            message_end,
            think_start,
            think_end,
        } = self.markers;
        let text = |text: &str| ClefPromptPiece::Text(text.to_owned());
        let prefix = [
            ClefPromptPiece::Marker(message_start),
            text(
                "system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.",
            ),
            ClefPromptPiece::Marker(message_end),
            text("\n"),
            ClefPromptPiece::Marker(message_start),
            text("user\nSTATE:\n"),
            text(state),
            text("\n\nSCHEMA FIELDS:\n"),
        ];
        let suffix = [
            text("\n"),
            ClefPromptPiece::Marker(message_end),
            text("\n"),
            ClefPromptPiece::Marker(message_start),
            text("assistant\n"),
            ClefPromptPiece::Marker(think_start),
            text("\n\n"),
            ClefPromptPiece::Marker(think_end),
            text("\n\nJOINT SCHEMA DECISIONS:"),
        ];
        let prompt_pieces: Vec<&ClefPromptPiece> = prefix
            .iter()
            .chain(
                questions
                    .iter()
                    .flat_map(|ClefQuestionPieces { pieces, .. }| pieces),
            )
            .chain(&suffix)
            .collect();

        prompt_pieces
            .iter()
            .map(|piece| match piece {
                ClefPromptPiece::Marker(token_id) => Ok(vec![*token_id]),
                ClefPromptPiece::Text(text)
                | ClefPromptPiece::Instructions(text)
                | ClefPromptPiece::OptionPayload(text) => self
                    .tokenizer
                    .encode(text)
                    .map_err(ClefError::TextNotEncodable),
            })
            .collect::<Result<Vec<Vec<u32>>, ClefError>>()
            .and_then(|encoded_pieces| {
                Self::pending_round_of(&prompt_pieces, encoded_pieces, questions)
            })
            .map(|pending_round| RenderedRound {
                rows_request: DecisionRowsRequest::sharing_common_prefix(
                    WholeDecisionRow {
                        token_ids: pending_round.token_ids.clone(),
                        readout: WholeDecisionRowReadout::FinalHiddenStates {
                            token_offsets: (0..pending_round.token_ids.len()).collect(),
                        },
                        shareable_token_count: 0,
                    },
                    Vec::new(),
                ),
                pending_round,
            })
    }
}

impl DecisionCodec for ClefDecisionCodec {
    type PendingRound = ClefPendingRound;
    type Error = ClefError;

    fn advance(
        &self,
        DecisionRequest { questions, .. }: &DecisionRequest,
        pending_round: &Self::PendingRound,
        row_readout_vectors: &[DecisionRowReadoutVectors],
    ) -> Result<DecisionProgress<Self::PendingRound>, Self::Error> {
        let [DecisionRowReadoutVectors { vectors }] = row_readout_vectors else {
            return Err(ClefError::RowReadoutCountMismatch {
                row_readout_count: row_readout_vectors.len(),
            });
        };

        self.head
            .question_logits(vectors, pending_round, &self.output_embeddings)?
            .into_iter()
            .zip(questions.iter().zip(&pending_round.questions))
            .map(
                |(logits, (DecisionQuestion { name, .. }, question_spans))| {
                    let mut request_ordered_logits: Vec<RequestOrderedLogit> = question_spans
                        .option_request_indices
                        .iter()
                        .zip(logits)
                        .map(|(&request_index, logit)| RequestOrderedLogit {
                            request_index,
                            logit,
                        })
                        .collect();

                    request_ordered_logits
                        .sort_by_key(|&RequestOrderedLogit { request_index, .. }| request_index);

                    QuestionScores::from_scores(
                        name.clone(),
                        &request_ordered_logits
                            .iter()
                            .map(|&RequestOrderedLogit { logit, .. }| logit)
                            .collect::<Vec<f64>>(),
                    )
                    .map_err(ClefError::QuestionScoresInvalid)
                },
            )
            .collect::<Result<Vec<QuestionScores>, Self::Error>>()
            .map(|question_scores| DecisionProgress::Completed { question_scores })
    }

    fn render_decision_rows(
        &self,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<Self::PendingRound>, Self::Error> {
        request
            .validated_questions()
            .map_err(ClefError::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                iter::once(first)
                    .chain(later)
                    .zip(1_usize..)
                    .map(|(question, field_number)| Self::question_pieces(question, field_number))
                    .collect::<Result<Vec<ClefQuestionPieces>, ClefError>>()
            })
            .and_then(|questions| self.rendered_round(&request.state, &questions))
    }
}
