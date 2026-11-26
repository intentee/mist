#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefQuestionKind {
    YesOrNo,
    Choice,
    Score,
}

impl ClefQuestionKind {
    #[must_use]
    pub const fn type_name(self) -> &'static str {
        match self {
            Self::YesOrNo => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}
