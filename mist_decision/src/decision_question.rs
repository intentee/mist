use crate::decision_question_kind::DecisionQuestionKind;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DecisionQuestion {
    pub name: String,
    pub instructions: String,
    pub kind: DecisionQuestionKind,
}
