use std::iter;
use std::slice;

use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::validated_questions::ValidatedQuestions;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenized_decision_request::whole_decision_row::WholeDecisionRow;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::clef_error::ClefError;
use crate::clef_field_token_ids::ClefFieldTokenIds;
use crate::clef_option_payload::ClefOptionPayload;
use crate::clef_option_piece::ClefOptionPiece;
use crate::clef_pending_round::ClefPendingRound;
use crate::clef_prompt_markers::ClefPromptMarkers;
use crate::clef_prompt_piece::ClefPromptPiece;
use crate::clef_question_kind::ClefQuestionKind;
use crate::clef_question_pieces::ClefQuestionPieces;
use crate::clef_question_spans::ClefQuestionSpans;
use crate::clef_request_option::ClefRequestOption;
use crate::token_span::TokenSpan;

pub struct ClefPromptFormat {
    pub prefix_token_ids: Vec<u32>,
    pub schema_fields_heading_token_ids: Vec<u32>,
    pub suffix_token_ids: Vec<u32>,
    pub field: ClefFieldTokenIds,
}

impl ClefPromptFormat {
    /// # Errors
    ///
    /// Returns [`ClefError::MarkerNotInVocabulary`] when the tokenizer lacks a chat marker of the Clef prompt, or [`ClefError::FixedPromptTextNotEncodable`] when it cannot encode a constant text of the prompt.
    pub fn new(tokenizer: &ModelTokenizer) -> Result<Self, ClefError> {
        let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
        let text = |text: &str| ClefPromptPiece::Structure(TextPiece::Unencoded(text.to_owned()));

        ClefPromptMarkers::from_tokenizer(&mut memoizing_tokenizer).and_then(
            |ClefPromptMarkers {
                 message_start,
                 message_end,
                 think_start,
                 think_end,
             }| {
                Self::encoded(
                    &mut memoizing_tokenizer,
                    &[
                        Self::marker(&message_start),
                        text(
                            "system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.",
                        ),
                        Self::marker(&message_end),
                        text("\n"),
                        Self::marker(&message_start),
                        text("user\nSTATE:\n"),
                    ],
                )
                .and_then(|prefix_token_ids| {
                    Self::encoded(&mut memoizing_tokenizer, &[text("\n\nSCHEMA FIELDS:\n")])
                        .and_then(|schema_fields_heading_token_ids| {
                            Self::encoded(
                                &mut memoizing_tokenizer,
                                &[
                                    text("\n"),
                                    Self::marker(&message_end),
                                    text("\n"),
                                    Self::marker(&message_start),
                                    text("assistant\n"),
                                    Self::marker(&think_start),
                                    text("\n\n"),
                                    Self::marker(&think_end),
                                    text("\n\nJOINT SCHEMA DECISIONS:"),
                                ],
                            )
                            .and_then(|suffix_token_ids| {
                                ClefFieldTokenIds::new(&mut memoizing_tokenizer).map(|field| Self {
                                    prefix_token_ids,
                                    schema_fields_heading_token_ids,
                                    suffix_token_ids,
                                    field,
                                })
                            })
                        })
                })
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`ClefError`] of an invalid request, of text the tokenizer cannot encode, of an option payload that cannot be written as JSON, or of a question whose span is empty.
    pub fn render_decision_rows(
        &self,
        tokenizer: &ModelTokenizer,
        request: &DecisionRequest,
    ) -> Result<RenderedRound<ClefPendingRound>, ClefError> {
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
            .and_then(|questions| self.rendered_round(tokenizer, &request.state, &questions))
    }

    fn encoded(
        memoizing_tokenizer: &mut MemoizingTokenizer,
        pieces: &[ClefPromptPiece],
    ) -> Result<Vec<u32>, ClefError> {
        pieces
            .iter()
            .map(|piece| {
                piece.token_ids(memoizing_tokenizer, ClefError::FixedPromptTextNotEncodable)
            })
            .collect::<Result<Vec<Vec<u32>>, ClefError>>()
            .map(|piece_token_ids| piece_token_ids.concat())
    }

    const fn marker(token_id: &u32) -> ClefPromptPiece<'_> {
        ClefPromptPiece::Structure(TextPiece::Encoded(slice::from_ref(token_id)))
    }

    fn option_pieces(
        &self,
        kind: &DecisionQuestionKind,
    ) -> Result<Vec<ClefOptionPiece<'_>>, ClefError> {
        let ClefFieldTokenIds {
            undescribed_affirmative_option,
            undescribed_negative_option,
            ..
        } = &self.field;

        match kind {
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => yes_description
                .as_deref()
                .map_or(
                    Ok(TextPiece::Encoded(undescribed_affirmative_option)),
                    |description| {
                        ClefOptionPayload::affirmative_option(description)
                            .json()
                            .map(TextPiece::Unencoded)
                    },
                )
                .and_then(|yes_payload| {
                    no_description
                        .as_deref()
                        .map_or(
                            Ok(TextPiece::Encoded(undescribed_negative_option)),
                            |description| {
                                ClefOptionPayload::negative_option(description)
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
        } = &self.field;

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
        tokenizer: &ModelTokenizer,
        state: &str,
        questions: &[ClefQuestionPieces],
    ) -> Result<RenderedRound<ClefPendingRound>, ClefError> {
        let Self {
            prefix_token_ids,
            schema_fields_heading_token_ids,
            suffix_token_ids,
            ..
        } = self;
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
        let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);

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

#[cfg(test)]
mod tests {
    use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
    use mist_tokenizer::tokenizer_error::TokenizerError;
    use mist_tokenizer_fixtures::tiny_tokenizer_path::tiny_tokenizer_path;

    use super::ClefPromptFormat;
    use crate::clef_error::ClefError;

    #[test]
    fn clef_prompt_format_with_a_tokenizer_that_cannot_encode_its_fixed_text_fails() {
        assert!(matches!(
            ClefPromptFormat::new(
                &OpenedTokenizer::open(&tiny_tokenizer_path())
                    .unwrap()
                    .model_tokenizer
            ),
            Err(ClefError::FixedPromptTextNotEncodable(
                TokenizerError::TextNotRepresentable { .. }
            ))
        ));
    }
}
