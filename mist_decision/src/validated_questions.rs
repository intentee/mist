use crate::decision_question::DecisionQuestion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ValidatedQuestions<'request> {
    pub first: &'request DecisionQuestion,
    pub later: &'request [DecisionQuestion],
}
