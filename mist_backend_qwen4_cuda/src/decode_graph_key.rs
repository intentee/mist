use std::num::NonZeroU32;

use crate::decode_graph_readout_kind::DecodeGraphReadoutKind;

/// Cache key identifying a bucketed pre/post-PLE decode CUDA graph pair.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DecodeGraphKey {
    pub readout_kind: DecodeGraphReadoutKind,
    pub bucket_size: NonZeroU32,
}
