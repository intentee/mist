#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogitSamplingBufferArgument {
    LogitRows,
    Pass1Partials,
    RowAllowedBitmasks,
    RowConfigs,
    RowDisallowedTokenIds,
    SampledRecords,
    VocabularyTokenBits,
}
