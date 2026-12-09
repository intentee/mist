use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;

use crate::openjev_option::OpenJevOption;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenJevQuestionPrompt {
    pub question_text: String,
    pub options: Vec<OpenJevOption>,
}

impl OpenJevQuestionPrompt {
    #[must_use]
    pub fn of_question(
        DecisionQuestion {
            instructions, kind, ..
        }: &DecisionQuestion,
    ) -> Self {
        match kind {
            DecisionQuestionKind::Choice { options } => Self {
                question_text: instructions.clone(),
                options: options
                    .iter()
                    .map(|ChoiceOption { key, description }| OpenJevOption {
                        key: key.clone(),
                        description: description.as_ref().map_or_else(String::new, Clone::clone),
                    })
                    .collect(),
            },
            DecisionQuestionKind::Score { levels } => Self {
                question_text: format!(
                    "{instructions} Rate along the ordered levels below (lowest first)."
                ),
                options: levels
                    .iter()
                    .enumerate()
                    .map(|(level_index, level)| OpenJevOption {
                        key: level_index.to_string(),
                        description: level.clone(),
                    })
                    .collect(),
            },
            DecisionQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => Self {
                question_text: instructions.clone(),
                options: vec![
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
            },
        }
    }

    fn yes_or_no_description(description: Option<&str>, unstated_description: &str) -> String {
        match description {
            Some(description) if !description.is_empty() => description.to_owned(),
            Some(_) | None => unstated_description.to_owned(),
        }
    }
}
