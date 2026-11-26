use std::iter;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decision_rows::whole_decision_row::WholeDecisionRow;
use mist_decision_rows::whole_decision_row_readout::WholeDecisionRowReadout;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision2_error::Decision2Error;
use crate::decision2_option_payload::Decision2OptionPayload;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Decision2PromptFormat {
    pub min_options: usize,
    pub max_choice_options: usize,
    pub max_score_levels: usize,
}

impl Default for Decision2PromptFormat {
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
        tokenizer: &ModelTokenizer,
        request: &DecisionRequest,
    ) -> Result<DecisionRowsRequest, Decision2Error> {
        request
            .validated_questions()
            .map_err(Decision2Error::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                self.question_row(tokenizer, &request.state, first)
                    .and_then(|first_row| {
                        later
                            .iter()
                            .map(|question| self.question_row(tokenizer, &request.state, question))
                            .collect::<Result<Vec<WholeDecisionRow>, Decision2Error>>()
                            .map(|later_rows| {
                                DecisionRowsRequest::sharing_common_prefix(first_row, later_rows)
                            })
                    })
            })
    }

    fn option_payloads(kind: &DecisionQuestionKind) -> Vec<Decision2OptionPayload> {
        match kind {
            DecisionQuestionKind::Choice { options } => options
                .iter()
                .map(|ChoiceOption { key, description }| Decision2OptionPayload {
                    description: description.clone(),
                    key: key.clone(),
                })
                .collect(),
            DecisionQuestionKind::Score { levels } => levels
                .iter()
                .enumerate()
                .map(|(level_index, level)| Decision2OptionPayload {
                    description: Some(level.clone()),
                    key: level_index.to_string(),
                })
                .collect(),
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => vec![
                Decision2OptionPayload {
                    description: Some(no_description.clone().unwrap_or_else(|| "No".to_owned())),
                    key: "false".to_owned(),
                },
                Decision2OptionPayload {
                    description: Some(yes_description.clone().unwrap_or_else(|| "Yes".to_owned())),
                    key: "true".to_owned(),
                },
            ],
        }
    }

    fn question_row(
        &self,
        tokenizer: &ModelTokenizer,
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
        let option_payloads = Self::option_payloads(kind);

        if instructions.is_empty() {
            return Err(Decision2Error::InstructionsEmpty {
                question_name: name.clone(),
            });
        }

        if !(self.min_options..=max_option_count).contains(&option_payloads.len()) {
            return Err(Decision2Error::OptionCountOutOfRange {
                question_name: name.clone(),
                option_count: option_payloads.len(),
                min_option_count: self.min_options,
                max_option_count,
            });
        }

        tokenizer
            .encode(&format!(
                "Context:\n{state}\n\nTask type: {task_type}\nQuestion:\n{instructions}\nOptions:"
            ))
            .map_err(Decision2Error::TextNotEncodable)
            .and_then(|prefix_token_ids| {
                option_payloads
                    .iter()
                    .map(|option_payload| {
                        serde_json::to_string(option_payload)
                            .map_err(Decision2Error::OptionNotSerializable)
                            .and_then(|option_json| {
                                tokenizer
                                    .encode(&format!("\n<option>\n{option_json}\n</option>"))
                                    .map_err(Decision2Error::TextNotEncodable)
                            })
                    })
                    .collect::<Result<Vec<Vec<u32>>, Decision2Error>>()
                    .and_then(|option_token_ids| {
                        tokenizer
                            .encode(
                                "\n\nSelect the single option best supported by the context and instructions.\nDecision:",
                            )
                            .map_err(Decision2Error::TextNotEncodable)
                            .map(|suffix_token_ids| {
                                Self::question_row_of_segments(prefix_token_ids, option_token_ids, suffix_token_ids)
                            })
                    })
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
            readout: WholeDecisionRowReadout::FinalHiddenStates {
                token_offsets: readout_offsets,
            },
            shareable_token_count: prefix_token_count,
        }
    }
}
