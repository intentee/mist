use std::num::NonZeroU32;

/// Cache key identifying a bucketed single-token MTP draft CUDA graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MtpDraftGraphKey {
    pub bucket_size: NonZeroU32,
}
