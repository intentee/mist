#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutKind {
    FinalHiddenState,
    HighestVocabularyLogit,
    Logits,
}
