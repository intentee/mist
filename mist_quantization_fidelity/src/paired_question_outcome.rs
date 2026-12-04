#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedQuestionOutcome {
    pub reference_correct: bool,
    pub candidate_correct: bool,
}
