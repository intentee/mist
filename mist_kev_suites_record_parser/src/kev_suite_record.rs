use serde::Deserialize;
use serde::de::IgnoredAny;

use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

use crate::constants::NO_OPTION_INDEX;
use crate::constants::YES_OPTION_INDEX;
use crate::kev_suite_description::KevSuiteDescription;
use crate::kev_suite_entries::KevSuiteEntries;
use crate::kev_suite_entry::KevSuiteEntry;
use crate::kev_suite_question::KevSuiteQuestion;
use crate::kev_suite_records_error::KevSuiteRecordsError;
use crate::kev_suite_request::KevSuiteRequest;
use crate::kev_suite_text::KevSuiteText;
use crate::kev_suite_yes_or_no_criteria::KevSuiteYesOrNoCriteria;
use crate::labelled_decision_request::LabelledDecisionRequest;

struct LabelledQuestion {
    question: DecisionQuestion,
    expected_option_index: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KevSuiteRecord {
    pub state: KevSuiteText,
    pub questions: KevSuiteEntries<KevSuiteQuestion>,
    #[serde(rename = "_meta")]
    pub meta: IgnoredAny,
}

impl KevSuiteRecord {
    /// # Errors
    ///
    /// Returns the [`KevSuiteRecordsError`] of a choice labelled with none of its options or of a score labelled past its levels.
    pub fn request(self) -> Result<KevSuiteRequest, KevSuiteRecordsError> {
        self.questions
            .entries
            .into_iter()
            .map(|KevSuiteEntry { key, value }| Self::labelled_question(key, value))
            .collect::<Result<Vec<Option<LabelledQuestion>>, KevSuiteRecordsError>>()
            .map(|labelled_questions| {
                self.state
                    .expressible_text()
                    .and_then(|state| {
                        labelled_questions
                            .into_iter()
                            .collect::<Option<Vec<LabelledQuestion>>>()
                            .map(|labelled_questions| {
                                labelled_questions.into_iter().fold(
                                    LabelledDecisionRequest {
                                        request: DecisionRequest {
                                            state,
                                            questions: Vec::new(),
                                        },
                                        expected_option_index_of_each_question: Vec::new(),
                                    },
                                    |mut labelled_request,
                                     LabelledQuestion {
                                         question,
                                         expected_option_index,
                                     }| {
                                        labelled_request.request.questions.push(question);
                                        labelled_request
                                            .expected_option_index_of_each_question
                                            .push(expected_option_index);

                                        labelled_request
                                    },
                                )
                            })
                    })
                    .map_or(KevSuiteRequest::HoldsNonText, KevSuiteRequest::Expressible)
            })
    }

    fn choice_option(
        KevSuiteEntry { key, value }: KevSuiteEntry<KevSuiteDescription>,
    ) -> Option<ChoiceOption> {
        (!value.is_non_text()).then(|| ChoiceOption {
            key,
            description: value.description(),
        })
    }

    fn labelled_question(
        name: String,
        question: KevSuiteQuestion,
    ) -> Result<Option<LabelledQuestion>, KevSuiteRecordsError> {
        match question {
            KevSuiteQuestion::Choice {
                instructions,
                criteria,
                label,
                ..
            } => instructions
                .expressible_text()
                .and_then(|instructions| {
                    criteria
                        .entries
                        .into_iter()
                        .map(Self::choice_option)
                        .collect::<Option<Vec<ChoiceOption>>>()
                        .map(|options| {
                            match options
                                .iter()
                                .position(|ChoiceOption { key, .. }| *key == label)
                            {
                                Some(expected_option_index) => Ok(LabelledQuestion {
                                    question: DecisionQuestion {
                                        name,
                                        instructions,
                                        kind: DecisionQuestionKind::Choice { options },
                                    },
                                    expected_option_index,
                                }),
                                None => Err(KevSuiteRecordsError::ChoiceLabelNotAnOption {
                                    question_name: name,
                                    label,
                                }),
                            }
                        })
                })
                .transpose(),
            KevSuiteQuestion::YesOrNo {
                instructions,
                criteria,
                label,
                ..
            } => Ok(instructions.expressible_text().and_then(|instructions| {
                Self::yes_or_no(criteria).map(|kind| LabelledQuestion {
                    question: DecisionQuestion {
                        name,
                        instructions,
                        kind,
                    },
                    expected_option_index: if label {
                        YES_OPTION_INDEX
                    } else {
                        NO_OPTION_INDEX
                    },
                })
            })),
            KevSuiteQuestion::Score {
                instructions,
                criteria,
                label,
                ..
            } => instructions
                .expressible_text()
                .and_then(|instructions| {
                    criteria
                        .into_iter()
                        .map(KevSuiteText::expressible_text)
                        .collect::<Option<Vec<String>>>()
                        .map(|levels| {
                            let level_count = levels.len();

                            if label < level_count {
                                Ok(LabelledQuestion {
                                    question: DecisionQuestion {
                                        name,
                                        instructions,
                                        kind: DecisionQuestionKind::Score { levels },
                                    },
                                    expected_option_index: label,
                                })
                            } else {
                                Err(KevSuiteRecordsError::ScoreLabelPastTheLevels {
                                    question_name: name,
                                    level_index: label,
                                    level_count,
                                })
                            }
                        })
                })
                .transpose(),
        }
    }

    fn yes_or_no(criteria: Option<KevSuiteYesOrNoCriteria>) -> Option<DecisionQuestionKind> {
        match criteria {
            None => Some(DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: None,
            }),
            Some(KevSuiteYesOrNoCriteria {
                yes_description,
                no_description,
            }) => (!yes_description.is_non_text() && !no_description.is_non_text()).then(|| {
                DecisionQuestionKind::YesOrNo {
                    no_description: no_description.description(),
                    yes_description: yes_description.description(),
                }
            }),
        }
    }
}
