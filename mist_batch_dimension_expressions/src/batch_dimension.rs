#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchDimension {
    ForwardPassAttentionKeySplitThreadBlocksPerToken,
    ForwardPassAttentionQueryTiles,
    ForwardPassConvolutionTokenChunks,
    ForwardPassDeltaRuleChunks,
    ForwardPassSequences,
    ForwardPassTokens,
    ReadoutGatherFinalHiddenRows,
    ReadoutGatherReadoutRows,
    ReadoutProgramChunkRows,
}
