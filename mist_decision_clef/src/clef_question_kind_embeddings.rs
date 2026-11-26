use crate::clef_question_kind::ClefQuestionKind;

pub struct ClefQuestionKindEmbeddings {
    pub yes_or_no: Vec<f64>,
    pub choice: Vec<f64>,
    pub score: Vec<f64>,
}

impl ClefQuestionKindEmbeddings {
    pub fn embedding(&self, kind: ClefQuestionKind) -> &[f64] {
        match kind {
            ClefQuestionKind::YesOrNo => &self.yes_or_no,
            ClefQuestionKind::Choice => &self.choice,
            ClefQuestionKind::Score => &self.score,
        }
    }
}
