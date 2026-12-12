#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogitSamplingBufferArgument {
    LogitRows,
    RowAllowedBitmasks,
    RowConfigs,
    RowDisallowedTokenIds,
    SampledRecords,
    VocabularyTokenBits,
}
