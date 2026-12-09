#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogitArgmaxBufferArgument {
    HighestLogits,
    LogitRows,
    VocabularyTokenBits,
}
