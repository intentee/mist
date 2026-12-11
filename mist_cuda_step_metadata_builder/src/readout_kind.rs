#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutKind {
    HighestVocabularyLogit,
    Logits,
}
