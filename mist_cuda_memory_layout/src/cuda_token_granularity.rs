use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaTokenGranularity {
    pub tokens_per_kv_page: NonZeroU32,
    pub tokens_per_delta_rule_chunk: NonZeroU32,
}
