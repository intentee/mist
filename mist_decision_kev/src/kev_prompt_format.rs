use std::iter;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::kev_error::KevError;
use crate::kev_prompt_markers::KevPromptMarkers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KevPromptFormat {
    pub markers: KevPromptMarkers,
    pub max_option_count: usize,
}

impl KevPromptFormat {
    /// # Errors
    ///
    /// Returns the [`KevError`] of a request that is invalid, that holds a question with more options than Kev scores, or whose text cannot be encoded.
    pub fn render_decision_rows(
        &self,
        tokenizer: &ModelTokenizer,
        request: &DecisionRequest,
    ) -> Result<DecisionRowsRequest, KevError> {
        request
            .validated_questions()
            .map_err(KevError::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                tokenizer
                    .encode(&request.state)
                    .map_err(KevError::TextNotEncodable)
                    .and_then(|state_token_ids| {
                        self.question_row(tokenizer, first).and_then(|first_row| {
                            later
                                .iter()
                                .map(|question| self.question_row(tokenizer, question))
                                .collect::<Result<Vec<DecisionRow>, KevError>>()
                                .map(|later_rows| DecisionRowsRequest {
                                    shared_prefix_token_ids: iter::once(self.markers.state_start)
                                        .chain(state_token_ids)
                                        .collect(),
                                    first_row,
                                    later_rows,
                                })
                        })
                    })
            })
    }

    fn option_texts(DecisionQuestion { kind, .. }: &DecisionQuestion) -> Vec<String> {
        let labelled = |label: &str, description: &Option<String>| {
            description.as_ref().map_or_else(
                || label.to_owned(),
                |description| format!("{label}: {description}"),
            )
        };

        match kind {
            DecisionQuestionKind::Choice { options } => options
                .iter()
                .map(|ChoiceOption { key, description }| labelled(key, description))
                .collect(),
            DecisionQuestionKind::Score { levels } => levels.clone(),
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => vec![
                labelled("no", no_description),
                labelled("yes", yes_description),
            ],
        }
    }

    fn question_row(
        &self,
        tokenizer: &ModelTokenizer,
        question: &DecisionQuestion,
    ) -> Result<DecisionRow, KevError> {
        let option_texts = Self::option_texts(question);

        if option_texts.len() > self.max_option_count {
            return Err(KevError::QuestionOptionCountExceeded {
                question_name: question.name.clone(),
                option_count: option_texts.len(),
                max_option_count: self.max_option_count,
            });
        }

        tokenizer
            .encode(&question.instructions)
            .and_then(|instruction_token_ids| {
                option_texts
                    .iter()
                    .map(|option_text| tokenizer.encode(option_text))
                    .collect::<Result<Vec<Vec<u32>>, _>>()
                    .map(|option_token_ids| {
                        let mut token_ids: Vec<u32> = iter::once(self.markers.question_start)
                            .chain(instruction_token_ids)
                            .collect();
                        let mut suffix_token_offsets = Vec::new();

                        for option in option_token_ids {
                            token_ids.push(self.markers.option_start);
                            token_ids.extend(option);
                            suffix_token_offsets.push(token_ids.len());
                            token_ids.push(self.markers.option_end);
                        }

                        suffix_token_offsets.push(token_ids.len());
                        token_ids.push(self.markers.decision_point);

                        DecisionRow {
                            suffix_token_ids: token_ids,
                            readout: DecisionRowReadout::FinalHiddenStates {
                                suffix_token_offsets,
                            },
                        }
                    })
            })
            .map_err(KevError::TextNotEncodable)
    }
}
