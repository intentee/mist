use std::num::NonZeroU32;

use mist_cuda_kernels::round_count::RoundCount;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
    pub query_key_rows: RoundCount,
    pub value_rows: RoundCount,
}
