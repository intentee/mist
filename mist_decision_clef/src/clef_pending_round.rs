use crate::clef_question_spans::ClefQuestionSpans;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClefPendingRound {
    pub token_ids: Vec<u32>,
    pub questions: Vec<ClefQuestionSpans>,
}
