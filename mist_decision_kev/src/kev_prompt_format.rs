use std::iter;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::validated_questions::ValidatedQuestions;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::kev_error::KevError;
use crate::kev_option_name::KevOptionName;
use crate::kev_prompt_markers::KevPromptMarkers;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KevPromptFormat {
    pub markers: KevPromptMarkers,
    pub negative_option_name: KevOptionName,
    pub affirmative_option_name: KevOptionName,
    pub max_option_count: usize,
}

impl KevPromptFormat {
    /// # Errors
    ///
    /// Returns [`KevError::FixedPromptTextNotEncodable`] when the tokenizer cannot encode the names of yes-or-no options.
    pub fn new(
        markers: KevPromptMarkers,
        tokenizer: &ModelTokenizer,
        max_option_count: usize,
    ) -> Result<Self, KevError> {
        KevOptionName::new(tokenizer, "no").and_then(|negative_option_name| {
            KevOptionName::new(tokenizer, "yes").map(|affirmative_option_name| Self {
                markers,
                negative_option_name,
                affirmative_option_name,
                max_option_count,
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`KevError`] of a request that is invalid, that holds a question with more options than Kev scores, or whose text cannot be encoded.
    pub fn render_decision_rows(
        &self,
        tokenizer: &ModelTokenizer,
        request: &DecisionRequest,
    ) -> Result<DecisionRowsRequest, KevError> {
        let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);

        request
            .validated_questions()
            .map_err(KevError::DecisionRequestInvalid)
            .and_then(|ValidatedQuestions { first, later }| {
                memoizing_tokenizer
                    .encode(&request.state)
                    .map_err(KevError::TextNotEncodable)
                    .and_then(|state_token_ids| {
                        let shared_prefix_token_ids: Vec<u32> =
                            iter::once(self.markers.state_start)
                                .chain(state_token_ids)
                                .collect();
                        let shared_prefix_token_count = shared_prefix_token_ids.len();

                        self.question_row(
                            &mut memoizing_tokenizer,
                            shared_prefix_token_count,
                            first,
                        )
                        .and_then(|first_row| {
                            later
                                .iter()
                                .map(|question| {
                                    self.question_row(
                                        &mut memoizing_tokenizer,
                                        shared_prefix_token_count,
                                        question,
                                    )
                                })
                                .collect::<Result<Vec<DecisionRow>, KevError>>()
                                .map(|later_rows| DecisionRowsRequest {
                                    shared_prefix_token_ids,
                                    first_row,
                                    later_rows,
                                })
                        })
                    })
            })
    }

    fn option_pieces(
        &self,
        DecisionQuestion { kind, .. }: &DecisionQuestion,
    ) -> Vec<TextPiece<'_>> {
        match kind {
            DecisionQuestionKind::Choice { options } => options
                .iter()
                .map(|ChoiceOption { key, description }| {
                    TextPiece::Unencoded(description.as_ref().map_or_else(
                        || key.clone(),
                        |description| KevOptionName::described_text(key, description),
                    ))
                })
                .collect(),
            DecisionQuestionKind::Score { levels } => {
                levels.iter().cloned().map(TextPiece::Unencoded).collect()
            }
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => vec![
                self.negative_option_name
                    .option_piece(no_description.as_deref()),
                self.affirmative_option_name
                    .option_piece(yes_description.as_deref()),
            ],
        }
    }

    fn question_row(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer,
        shared_prefix_token_count: usize,
        question: &DecisionQuestion,
    ) -> Result<DecisionRow, KevError> {
        let option_pieces = self.option_pieces(question);

        if option_pieces.len() > self.max_option_count {
            return Err(KevError::QuestionOptionCountExceeded {
                question_name: question.name.clone(),
                option_count: option_pieces.len(),
                max_option_count: self.max_option_count,
            });
        }

        memoizing_tokenizer
            .encode(&question.instructions)
            .and_then(|instruction_token_ids| {
                option_pieces
                    .iter()
                    .map(|option_piece| option_piece.token_ids(memoizing_tokenizer))
                    .collect::<Result<Vec<Vec<u32>>, _>>()
                    .map(|option_token_ids| {
                        let mut token_ids: Vec<u32> = iter::once(self.markers.question_start)
                            .chain(instruction_token_ids)
                            .collect();
                        let mut row_token_offsets = Vec::new();

                        for option in option_token_ids {
                            token_ids.push(self.markers.option_start);
                            token_ids.extend(option);
                            row_token_offsets
                                .push(shared_prefix_token_count.saturating_add(token_ids.len()));
                            token_ids.push(self.markers.option_end);
                        }

                        row_token_offsets
                            .push(shared_prefix_token_count.saturating_add(token_ids.len()));
                        token_ids.push(self.markers.decision_point);

                        DecisionRow {
                            suffix_token_ids: token_ids,
                            readout: DecisionRowReadout::FinalHiddenStates { row_token_offsets },
                        }
                    })
            })
            .map_err(KevError::TextNotEncodable)
    }
}
