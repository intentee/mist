#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5Quantity {
    ConvolutionStateBytesPerLayer,
    ConvolutionStateElementsPerLayer,
    DeltaRuleStateBytesPerLayer,
    DeltaRuleStateElementsPerLayer,
    FullAttentionLayerCount,
    KvCacheBytesPerToken,
    KvCacheElementsPerToken,
    LinearAttentionLayerCount,
    RecurrentStateBytesPerLayer,
    RecurrentStateBytesPerSequence,
    VisionMergedPatchCount,
    VisionMergerHiddenWidth,
    VisionQueryKeyValueWidth,
}
