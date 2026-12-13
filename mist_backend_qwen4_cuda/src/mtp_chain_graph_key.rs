use std::num::NonZeroU32;

/// Cache key identifying a bucketed multi-step GPU-chained MTP draft CUDA graph (`d2 -> ... -> d_K`).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MtpChainGraphKey {
    pub bucket_size: NonZeroU32,
    pub chain_depth: NonZeroU32,
}
