use std::collections::BTreeSet;

use crate::choice_option::ChoiceOption;
use crate::decision_question::DecisionQuestion;
use crate::decision_question_kind::DecisionQuestionKind;
use crate::decision_request_error::DecisionRequestError;
use crate::validated_questions::ValidatedQuestions;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DecisionRequest {
    pub state: String,
    pub questions: Vec<DecisionQuestion>,
}

impl DecisionRequest {
    /// # Errors
    ///
    /// Returns the [`DecisionRequestError`] of a request without questions, with a question name used twice, with a question without options, or with a choice option declared twice.
    pub fn validated_questions(&self) -> Result<ValidatedQuestions<'_>, DecisionRequestError> {
        let (first, later) = self
            .questions
            .split_first()
            .ok_or(DecisionRequestError::NoQuestions)?;
        let mut question_names = BTreeSet::new();

        self.questions
            .iter()
            .try_for_each(|DecisionQuestion { name, kind, .. }| {
                if !question_names.insert(name) {
                    return Err(DecisionRequestError::QuestionNameDuplicated {
                        question_name: name.clone(),
                    });
                }

                match kind {
                    DecisionQuestionKind::Choice { options } => {
                        Self::validate_choice_options(name, options)
                    }
                    DecisionQuestionKind::Score { levels } if levels.is_empty() => {
                        Err(DecisionRequestError::QuestionWithoutOptions {
                            question_name: name.clone(),
                        })
                    }
                    DecisionQuestionKind::Score { .. } | DecisionQuestionKind::YesOrNo { .. } => {
                        Ok(())
                    }
                }
            })
            .map(|()| ValidatedQuestions { first, later })
    }

    fn validate_choice_options(
        question_name: &str,
        options: &[ChoiceOption],
    ) -> Result<(), DecisionRequestError> {
        if options.is_empty() {
            return Err(DecisionRequestError::QuestionWithoutOptions {
                question_name: question_name.to_owned(),
            });
        }

        let mut keys = BTreeSet::new();

        options.iter().try_for_each(|ChoiceOption { key, .. }| {
            if keys.insert(key) {
                Ok(())
            } else {
                Err(DecisionRequestError::ChoiceOptionDuplicated {
                    question_name: question_name.to_owned(),
                    key: key.clone(),
                })
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::DecisionRequest;
    use crate::choice_option::ChoiceOption;
    use crate::decision_question::DecisionQuestion;
    use crate::decision_question_kind::DecisionQuestionKind;
    use crate::decision_request_error::DecisionRequestError;
    use crate::validated_questions::ValidatedQuestions;

    fn question(name: &str, kind: DecisionQuestionKind) -> DecisionQuestion {
        DecisionQuestion {
            name: name.to_owned(),
            instructions: "Which?".to_owned(),
            kind,
        }
    }

    fn choice(keys: &[&str]) -> DecisionQuestionKind {
        DecisionQuestionKind::Choice {
            options: keys
                .iter()
                .map(|key| ChoiceOption {
                    key: (*key).to_owned(),
                    description: None,
                })
                .collect(),
        }
    }

    fn request(questions: Vec<DecisionQuestion>) -> DecisionRequest {
        DecisionRequest {
            state: "state".to_owned(),
            questions,
        }
    }

    #[test]
    fn valid_request_splits_its_first_question_from_the_later_ones() {
        let request = request(vec![
            question("team", choice(&["billing", "shipping"])),
            question(
                "urgency",
                DecisionQuestionKind::Score {
                    levels: vec!["low".to_owned(), "high".to_owned()],
                },
            ),
            question(
                "angry",
                DecisionQuestionKind::YesOrNo {
                    no_description: None,
                    yes_description: Some("shouting".to_owned()),
                },
            ),
        ]);

        assert_eq!(
            request.validated_questions().unwrap(),
            ValidatedQuestions {
                first: request.questions.first().unwrap(),
                later: request.questions.get(1..).unwrap(),
            }
        );
    }

    #[test]
    fn request_without_questions_is_rejected() {
        assert!(matches!(
            request(Vec::new()).validated_questions(),
            Err(DecisionRequestError::NoQuestions)
        ));
    }

    #[test]
    fn question_name_used_twice_is_rejected() {
        assert!(matches!(
            request(vec![question("team", choice(&["a"])), question("team", choice(&["b"]))])
                .validated_questions(),
            Err(DecisionRequestError::QuestionNameDuplicated { question_name }) if question_name == "team"
        ));
    }

    #[test]
    fn choice_without_options_is_rejected() {
        assert!(matches!(
            request(vec![question("team", choice(&[]))]).validated_questions(),
            Err(DecisionRequestError::QuestionWithoutOptions { question_name }) if question_name == "team"
        ));
    }

    #[test]
    fn score_without_levels_is_rejected() {
        assert!(matches!(
            request(vec![question(
                "urgency",
                DecisionQuestionKind::Score { levels: Vec::new() }
            )])
            .validated_questions(),
            Err(DecisionRequestError::QuestionWithoutOptions { question_name }) if question_name == "urgency"
        ));
    }

    #[test]
    fn choice_option_declared_twice_is_rejected() {
        assert!(matches!(
            request(vec![question("team", choice(&["a", "a"]))]).validated_questions(),
            Err(DecisionRequestError::ChoiceOptionDuplicated { question_name, key })
                if question_name == "team" && key == "a"
        ));
    }
}
