#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5VisionEncoder {
    pub block_count: usize,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub input_channels: u64,
    pub temporal_patch_size: u64,
    pub patch_size: u64,
    pub position_embedding_count: u64,
    pub spatial_merge_size: u64,
}

impl Qwen3_5VisionEncoder {
    #[must_use]
    pub fn checked_merger_hidden_width(&self) -> Option<u64> {
        self.spatial_merge_size
            .checked_mul(self.spatial_merge_size)
            .and_then(|merged_patch_count| self.hidden_size.checked_mul(merged_patch_count))
    }

    #[must_use]
    pub const fn checked_query_key_value_projection_width(&self) -> Option<u64> {
        self.hidden_size.checked_mul(3)
    }
}
