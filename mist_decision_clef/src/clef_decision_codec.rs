use std::iter;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_progress::DecisionProgress;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::question_scores::QuestionScores;
use mist_decision::rendered_round::RenderedRound;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decision_rows::whole_decision_row::WholeDecisionRow;
use mist_readout_program::readout_program::ReadoutProgram;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::clef_error::ClefError;
use crate::clef_field_token_ids::ClefFieldTokenIds;
use crate::clef_joint_head::ClefJointHead;
use crate::clef_model_variant::ClefModelVariant;
use crate::clef_option_payload::ClefOptionPayload;
use crate::clef_option_piece::ClefOptionPiece;
use crate::clef_output_embeddings::ClefOutputEmbeddings;
use crate::clef_pending_round::ClefPendingRound;
use crate::clef_prompt_format::ClefPromptFormat;
use crate::clef_prompt_piece::ClefPromptPiece;
use crate::clef_question_kind::ClefQuestionKind;
use crate::clef_question_pieces::ClefQuestionPieces;
use crate::clef_question_spans::ClefQuestionSpans;
use crate::clef_request_option::ClefRequestOption;
use crate::request_ordered_logit::RequestOrderedLogit;
use crate::token_span::TokenSpan;

pub struct ClefDecisionCodec {
    head: ClefJointHead,
    output_embeddings: ClefOutputEmbeddings,
    prompt_format: ClefPromptFormat,
    tokenizer: ModelTokenizer,
}

impl ClefDecisionCodec {
    /// # Errors
    ///
    /// Returns [`ClefError::MarkerNotInVocabulary`] when the tokenizer lacks a chat marker of the Clef prompt, or [`ClefError::FixedPromptTextNotEncodable`] when it cannot encode a constant text of the prompt.
    pub fn new(
        tokenizer: ModelTokenizer,
        head: ClefJointHead,
        output_embeddings: ClefOutputEmbeddings,
    ) -> Result<Self, ClefError> {
        ClefPromptFormat::new(&tokenizer).map(|prompt_format| Self {
            head,
            output_embeddings,
            prompt_format,
            tokenizer,
        })
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of a tokenizer that lacks a chat marker or cannot encode a constant text of the prompt, or of a joint head or output embeddings that cannot be read from their validated checkpoints.
    pub fn read(
        variant: &dyn ClefModelVariant,
        backbone_checkpoint: &ValidatedSafetensorsCheckpoint,
        head_checkpoint: &ValidatedSafetensorsCheckpoint,
        readout_program: &ReadoutProgram,
        tokenizer: ModelTokenizer,
    ) -> Result<Self, ClefError> {
        ClefJointHead::read(head_checkpoint, *variant.head_layout(), readout_program).and_then(
            |head| {
                ClefOutputEmbeddings::read(variant.backbone_architecture(), backbone_checkpoint)
                    .and_then(|output_embeddings| Self::new(tokenizer, head, output_embeddings))
            },
        )
    }

    fn option_pieces(
        &self,
        kind: &DecisionQuestionKind,
    ) -> Result<Vec<ClefOptionPiece<'_>>, ClefError> {
        let ClefFieldTokenIds {
            undescribed_yes_option,
            undescribed_no_option,
            ..
        } = &self.prompt_format.field;

        match kind {
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => yes_description
                .as_deref()
                .map_or(
                    Ok(TextPiece::Encoded(undescribed_yes_option)),
                    |description| {
                        ClefOptionPayload::yes_option(description)
                            .json()
                            .map(TextPiece::Unencoded)
                    },
                )
                .and_then(|yes_payload| {
                    no_description
                        .as_deref()
                        .map_or(
                            Ok(TextPiece::Encoded(undescribed_no_option)),
                            |description| {
                                ClefOptionPayload::no_option(description)
                                    .json()
                                    .map(TextPiece::Unencoded)
                            },
                        )
                        .map(|no_payload| {
                            vec![
                                ClefOptionPiece {
                                    payload: yes_payload,
                                    request_index: 1,
                                },
                                ClefOptionPiece {
                                    payload: no_payload,
                                    request_index: 0,
                                },
                            ]
                        })
                }),
            DecisionQuestionKind::Choice { options } => {
                let mut request_options: Vec<ClefRequestOption> = options
                    .iter()
                    .enumerate()
                    .map(
                        |(request_index, ChoiceOption { key, description })| ClefRequestOption {
                            option_id: key.clone(),
                            description: description.clone(),
                            request_index,
                        },
                    )
                    .collect();

                request_options.sort_by(
                    |ClefRequestOption {
                         option_id: left, ..
                     },
                     ClefRequestOption {
                         option_id: right, ..
                     }| left.cmp(right),
                );

                Self::request_option_pieces(request_options)
            }
            DecisionQuestionKind::Score { levels } => Self::request_option_pieces(
                levels
                    .iter()
                    .enumerate()
                    .map(|(request_index, level)| ClefRequestOption {
                        option_id: request_index.to_string(),
                        description: Some(level.clone()),
                        request_index,
                    })
                    .collect(),
            ),
        }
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
                ClefPromptPiece::State(_) | ClefPromptPiece::Structure(_) => {}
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
        &self,
        DecisionQuestion {
            name,
            instructions,
            kind,
        }: &DecisionQuestion,
        field_number: usize,
    ) -> Result<ClefQuestionPieces<'_>, ClefError> {
        let question_kind = Self::question_kind(kind);
        let ClefFieldTokenIds {
            allowed_options_heading,
            option_line_end,
            field_end,
            ..
        } = &self.prompt_format.field;

        self.option_pieces(kind).map(|option_pieces| {
            let option_request_indices = option_pieces
                .iter()
                .map(|&ClefOptionPiece { request_index, .. }| request_index)
                .collect();

            ClefQuestionPieces {
                name: name.clone(),
                kind: question_kind,
                pieces: [
                    ClefPromptPiece::Structure(TextPiece::Unencoded(format!(
                        "\nFIELD {field_number}\nID: {name}\nTYPE: {}\nINSTRUCTION: ",
                        question_kind.type_name()
                    ))),
                    ClefPromptPiece::Instructions(if instructions.is_empty() {
                        name.clone()
                    } else {
                        instructions.clone()
                    }),
                    ClefPromptPiece::Structure(TextPiece::Encoded(allowed_options_heading)),
                ]
                .into_iter()
                .chain(option_pieces.into_iter().zip(1_usize..).flat_map(
                    |(ClefOptionPiece { payload, .. }, option_number)| {
                        [
                            ClefPromptPiece::Structure(TextPiece::Unencoded(format!(
                                "OPTION {option_number}: "
                            ))),
                            ClefPromptPiece::OptionPayload(payload),
                            ClefPromptPiece::Structure(TextPiece::Encoded(option_line_end)),
                        ]
                    },
                ))
                .chain([ClefPromptPiece::Structure(TextPiece::Encoded(field_end))])
                .collect(),
                option_request_indices,
            }
        })
    }

    fn rendered_round(
        &self,
        state: &str,
        questions: &[ClefQuestionPieces],
    ) -> Result<RenderedRound<ClefPendingRound>, ClefError> {
        let ClefPromptFormat {
            prefix_token_ids,
            schema_fields_heading_token_ids,
            suffix_token_ids,
            ..
        } = &self.prompt_format;
        let prefix = [
            ClefPromptPiece::Structure(TextPiece::Encoded(prefix_token_ids)),
            ClefPromptPiece::State(state.to_owned()),
            ClefPromptPiece::Structure(TextPiece::Encoded(schema_fields_heading_token_ids)),
        ];
        let suffix = [ClefPromptPiece::Structure(TextPiece::Encoded(
            suffix_token_ids,
        ))];
        let prompt_pieces: Vec<&ClefPromptPiece> = prefix
            .iter()
            .chain(
                questions
                    .iter()
                    .flat_map(|ClefQuestionPieces { pieces, .. }| pieces),
            )
            .chain(&suffix)
            .collect();
        let mut memoizing_tokenizer = MemoizingTokenizer::new(&self.tokenizer);

        prompt_pieces
            .iter()
            .map(|piece| piece.token_ids(&mut memoizing_tokenizer, ClefError::TextNotEncodable))
            .collect::<Result<Vec<Vec<u32>>, ClefError>>()
            .and_then(|encoded_pieces| {
                Self::pending_round_of(&prompt_pieces, encoded_pieces, questions)
            })
            .map(|pending_round| RenderedRound {
                rows_request: DecisionRowsRequest::sharing_common_prefix(
                    WholeDecisionRow {
                        token_ids: pending_round.token_ids.clone(),
                        readout: DecisionRowReadout::FinalHiddenStates {
                            row_token_offsets: (0..pending_round.token_ids.len()).collect(),
                        },
                        shareable_token_count: pending_round.token_ids.len(),
                    },
                    Vec::new(),
                ),
                pending_round,
            })
    }

    fn request_option_pieces(
        request_options: Vec<ClefRequestOption>,
    ) -> Result<Vec<ClefOptionPiece<'static>>, ClefError> {
        request_options
            .into_iter()
            .map(
                |ClefRequestOption {
                     option_id,
                     description,
                     request_index,
                 }| {
                    ClefOptionPayload {
                        description: description.as_deref(),
                        option_id: &option_id,
                    }
                    .json()
                    .map(|payload_json| ClefOptionPiece {
                        payload: TextPiece::Unencoded(payload_json),
                        request_index,
                    })
                },
            )
            .collect()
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
                    .map(|(question, field_number)| self.question_pieces(question, field_number))
                    .collect::<Result<Vec<ClefQuestionPieces>, ClefError>>()
            })
            .and_then(|questions| self.rendered_round(&request.state, &questions))
    }
}
