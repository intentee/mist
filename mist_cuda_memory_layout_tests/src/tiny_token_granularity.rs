use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_token_granularity::CudaTokenGranularity;

#[must_use]
pub const fn tiny_token_granularity() -> CudaTokenGranularity {
    CudaTokenGranularity {
        tokens_per_kv_page: NonZeroU32::MIN.saturating_add(63),
        tokens_per_delta_rule_chunk: NonZeroU32::MIN.saturating_add(7),
    }
}
