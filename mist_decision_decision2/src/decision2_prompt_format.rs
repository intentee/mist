use std::iter;

use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::validated_questions::ValidatedQuestions;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenized_decision_request::whole_decision_row::WholeDecisionRow;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::decision2_error::Decision2Error;
use crate::decision2_option_payload::Decision2OptionPayload;
use crate::decision2_prompt_encoder::Decision2PromptEncoder;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Decision2PromptFormat {
    pub min_options: usize,
    pub max_choice_options: usize,
    pub max_score_levels: usize,
}

impl Default for Decision2PromptFormat {
    /// The limits of the published `decision2/_vendor/dev2model` of `vllm-sr/Decision-2.0-Eos-0.8B` at `52cad37e`: 2 to `MAX_OPTIONS` (255) options in `data.py`, and 2 to 10 score levels in `infer.py`.
    fn default() -> Self {
        Self {
            min_options: 2,
            max_choice_options: 255,
            max_score_levels: 10,
        }
    }
}

impl Decision2PromptFormat {
    /// # Errors
    ///
    /// Returns the [`Decision2Error`] of a request that is invalid, whose question has empty instructions or an option count Decision-2.0 does not score, or whose text cannot be encoded.
    pub fn render_decision_rows(
        &self,
        prompt_encoder: &Decision2PromptEncoder,
        memoizing_tokenizer: &mut MemoizingTokenizer<'_>,
        request: &DecisionRequest,
    ) -> Result<DecisionRowsRequest, Decision2Error> {
        request
            .validated_questions()
            .map_err(Decision2Error::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                self.question_row(prompt_encoder, memoizing_tokenizer, &request.state, first)
                    .and_then(|first_row| {
                        later
                            .iter()
                            .map(|question| {
                                self.question_row(
                                    prompt_encoder,
                                    memoizing_tokenizer,
                                    &request.state,
                                    question,
                                )
                            })
                            .collect::<Result<Vec<WholeDecisionRow>, Decision2Error>>()
                            .map(|later_rows| {
                                DecisionRowsRequest::sharing_common_prefix(first_row, later_rows)
                            })
                    })
            })
    }

    fn option_pieces<'encoder>(
        Decision2PromptEncoder {
            undescribed_negative_option_token_ids,
            undescribed_affirmative_option_token_ids,
            ..
        }: &'encoder Decision2PromptEncoder,
        kind: &DecisionQuestionKind,
    ) -> Result<Vec<TextPiece<'encoder>>, Decision2Error> {
        let described = |option_payload: Decision2OptionPayload| {
            option_payload.segment_text().map(TextPiece::Unencoded)
        };

        match kind {
            DecisionQuestionKind::Choice { options } => options
                .iter()
                .map(|ChoiceOption { key, description }| {
                    described(Decision2OptionPayload {
                        description: description.clone(),
                        key: key.clone(),
                    })
                })
                .collect(),
            DecisionQuestionKind::Score { levels } => levels
                .iter()
                .enumerate()
                .map(|(level_index, level)| {
                    described(Decision2OptionPayload {
                        description: Some(level.clone()),
                        key: level_index.to_string(),
                    })
                })
                .collect(),
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => no_description
                .clone()
                .map_or(
                    Ok(TextPiece::Encoded(undescribed_negative_option_token_ids)),
                    |description| described(Decision2OptionPayload::negative_option(description)),
                )
                .and_then(|negative_option_piece| {
                    yes_description
                        .clone()
                        .map_or(
                            Ok(TextPiece::Encoded(undescribed_affirmative_option_token_ids)),
                            |description| {
                                described(Decision2OptionPayload::affirmative_option(description))
                            },
                        )
                        .map(|affirmative_option_piece| {
                            vec![negative_option_piece, affirmative_option_piece]
                        })
                }),
        }
    }

    fn question_row(
        &self,
        prompt_encoder: &Decision2PromptEncoder,
        memoizing_tokenizer: &mut MemoizingTokenizer,
        state: &str,
        DecisionQuestion {
            name,
            instructions,
            kind,
        }: &DecisionQuestion,
    ) -> Result<WholeDecisionRow, Decision2Error> {
        let max_option_count = match kind {
            DecisionQuestionKind::Score { .. } => self.max_score_levels,
            DecisionQuestionKind::Choice { .. } | DecisionQuestionKind::YesOrNo { .. } => {
                self.max_choice_options
            }
        };
        let task_type = match kind {
            DecisionQuestionKind::Choice { .. } => "choice",
            DecisionQuestionKind::Score { .. } => "score",
            DecisionQuestionKind::YesOrNo { .. } => "noul",
        };
        if instructions.is_empty() {
            return Err(Decision2Error::InstructionsEmpty {
                question_name: name.clone(),
            });
        }

        Self::option_pieces(prompt_encoder, kind).and_then(|option_pieces| {
            if !(self.min_options..=max_option_count).contains(&option_pieces.len()) {
                return Err(Decision2Error::OptionCountOutOfRange {
                    question_name: name.clone(),
                    option_count: option_pieces.len(),
                    min_option_count: self.min_options,
                    max_option_count,
                });
            }

            memoizing_tokenizer
                .encode(&format!(
                    "Context:\n{state}\n\nTask type: {task_type}\nQuestion:\n{instructions}\nOptions:"
                ))
                .and_then(|prefix_token_ids| {
                    option_pieces
                        .iter()
                        .map(|option_piece| option_piece.token_ids(memoizing_tokenizer))
                        .collect::<Result<Vec<Vec<u32>>, _>>()
                        .map(|option_token_ids| {
                            Self::question_row_of_segments(
                                prefix_token_ids,
                                option_token_ids,
                                prompt_encoder.decision_suffix_token_ids.clone(),
                            )
                        })
                })
                .map_err(Decision2Error::TextNotEncodable)
        })
    }

    fn question_row_of_segments(
        prefix_token_ids: Vec<u32>,
        option_token_ids: Vec<Vec<u32>>,
        suffix_token_ids: Vec<u32>,
    ) -> WholeDecisionRow {
        let prefix_token_count = prefix_token_ids.len();
        let mut token_ids = prefix_token_ids;
        let mut readout_offsets = Vec::new();

        for option in option_token_ids
            .into_iter()
            .chain(iter::once(suffix_token_ids))
        {
            token_ids.extend(option);
            readout_offsets.push(token_ids.len().saturating_sub(1));
        }

        WholeDecisionRow {
            token_ids,
            readout: DecisionRowReadout::FinalHiddenStates {
                row_token_offsets: readout_offsets,
            },
            shareable_token_count: prefix_token_count,
        }
    }
}
