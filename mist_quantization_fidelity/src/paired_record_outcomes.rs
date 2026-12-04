use crate::paired_question_outcome::PairedQuestionOutcome;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PairedRecordOutcomes {
    pub questions: Vec<PairedQuestionOutcome>,
}
