use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[must_use]
pub fn request_with_every_question_kind() -> DecisionRequest {
    DecisionRequest {
        state: "late".to_owned(),
        questions: vec![
            DecisionQuestion {
                name: "team".to_owned(),
                instructions: "Who?".to_owned(),
                kind: DecisionQuestionKind::Choice {
                    options: vec![
                        ChoiceOption {
                            key: "shipping".to_owned(),
                            description: Some("parcels".to_owned()),
                        },
                        ChoiceOption {
                            key: "billing".to_owned(),
                            description: None,
                        },
                    ],
                },
            },
            DecisionQuestion {
                name: "angry".to_owned(),
                instructions: String::new(),
                kind: DecisionQuestionKind::YesOrNo {
                    no_description: None,
                    yes_description: Some("loud".to_owned()),
                },
            },
            DecisionQuestion {
                name: "calm".to_owned(),
                instructions: "Calm?".to_owned(),
                kind: DecisionQuestionKind::YesOrNo {
                    no_description: Some("tense".to_owned()),
                    yes_description: None,
                },
            },
            DecisionQuestion {
                name: "urgency".to_owned(),
                instructions: "When?".to_owned(),
                kind: DecisionQuestionKind::Score {
                    levels: vec!["low".to_owned(), "high".to_owned()],
                },
            },
        ],
    }
}
