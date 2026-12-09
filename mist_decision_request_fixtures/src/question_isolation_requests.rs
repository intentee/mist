use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

pub struct QuestionIsolationRequests {
    pub alone: DecisionRequest,
    pub asked_second: DecisionRequest,
}

impl Default for QuestionIsolationRequests {
    fn default() -> Self {
        let state = "Two charges on my card!".to_owned();
        let angry_question = DecisionQuestion {
            name: "angry".to_owned(),
            instructions: "Is the customer angry?".to_owned(),
            kind: DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: Some("shouting".to_owned()),
            },
        };

        Self {
            alone: DecisionRequest {
                state: state.clone(),
                questions: vec![angry_question.clone()],
            },
            asked_second: DecisionRequest {
                state,
                questions: vec![
                    DecisionQuestion {
                        name: "team".to_owned(),
                        instructions: "Which team?".to_owned(),
                        kind: DecisionQuestionKind::Choice {
                            options: vec![
                                ChoiceOption {
                                    key: "billing".to_owned(),
                                    description: None,
                                },
                                ChoiceOption {
                                    key: "shipping".to_owned(),
                                    description: Some("late parcels".to_owned()),
                                },
                            ],
                        },
                    },
                    angry_question,
                ],
            },
        }
    }
}
