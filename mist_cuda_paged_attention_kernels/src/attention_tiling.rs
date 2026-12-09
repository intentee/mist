use std::ffi::c_uint;
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionTiling {
    pub key_split_keys: NonZeroU32,
    pub query_tile_max_tokens: c_uint,
    pub max_head_dimension: c_uint,
    pub warps: c_uint,
    pub mma_rows: c_uint,
    pub mma_columns: c_uint,
    pub mma_k: c_uint,
    pub key_tile_keys: c_uint,
    pub row_blocks_per_paired_thread_block: NonZeroU32,
}

impl AttentionTiling {
    pub(crate) const fn head_dimension_granularity(self) -> c_uint {
        self.warps.saturating_mul(self.mma_columns)
    }

    pub(crate) fn row_blocks_per_query_tile_and_key_value_head(
        self,
        tile_tokens: c_uint,
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
    ) -> c_uint {
        tile_tokens
            .saturating_mul(query_head_count.get() / key_value_head_count)
            .div_ceil(self.mma_rows)
    }
}
