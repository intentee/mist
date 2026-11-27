use std::num::NonZeroU32;

use mist_cuda_kernels::round_count::RoundCount;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionShape {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub query_rows: RoundCount,
    pub key_value_rows: RoundCount,
    pub query_elements: RoundCount,
    pub rotated_pair_count: NonZeroU32,
}
