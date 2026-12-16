use std::num::NonZeroU32;

/// Cache key identifying a deferred speculative-verification commit CUDA graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct VerifyCommitGraphKey {
    pub sequence_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub gdn_chunk_crossings: u32,
    pub gdn_crossing_pass1_sequences: u32,
}
