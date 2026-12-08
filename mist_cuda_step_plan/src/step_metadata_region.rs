#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepMetadataRegion {
    AttentionQueryTiles,
    ConvolutionTokenChunks,
    DeltaRuleChunks,
    MidSegmentSnapshotFragmentAddresses,
    MidSegmentSnapshotTokenCountsInSegment,
    ReadoutRowIndices,
    SequenceMidSegmentSnapshotCounts,
    SequenceMidSegmentSnapshotStarts,
    SequenceSlots,
    SequenceTokenCounts,
    SequenceTokenStarts,
    TokenIds,
    TokenKeySplitOffsets,
    TokenPageTableOffsets,
    TokenPositions,
}
