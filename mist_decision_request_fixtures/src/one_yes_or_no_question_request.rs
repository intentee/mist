use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[must_use]
pub fn one_yes_or_no_question_request() -> DecisionRequest {
    DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "angry".to_owned(),
            instructions: "Mad?".to_owned(),
            kind: DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: None,
            },
        }],
    }
}
