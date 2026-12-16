use std::num::NonZeroU32;

/// Cache key identifying a bucketed MTP chain initial-step (`d1` + advance) CUDA graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MtpChainInitialGraphKey {
    pub sequence_bucket_size: NonZeroU32,
    pub token_bucket_size: NonZeroU32,
}
