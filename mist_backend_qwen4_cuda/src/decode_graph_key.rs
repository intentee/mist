use std::num::NonZeroU32;

use crate::decode_graph_readout_kind::DecodeGraphReadoutKind;

/// Cache key identifying a bucketed pre/post-PLE decode or uniform speculative-verify CUDA graph pair.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DecodeGraphKey {
    pub readout_kind: DecodeGraphReadoutKind,
    pub sequence_bucket_size: NonZeroU32,
    pub tokens_per_sequence: NonZeroU32,
    pub defer_history_commit: bool,
}
