use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_quantity::Qwen3_5Quantity;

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
    /// # Errors
    ///
    /// Returns [`Qwen3_5ArchitectureError::QuantityPastU64`] naming the product that overflows.
    pub fn merger_hidden_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        self.spatial_merge_size
            .checked_mul(self.spatial_merge_size)
            .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                quantity: Qwen3_5Quantity::VisionMergedPatchCount,
            })
            .and_then(|merged_patch_count| {
                self.hidden_size.checked_mul(merged_patch_count).ok_or(
                    Qwen3_5ArchitectureError::QuantityPastU64 {
                        quantity: Qwen3_5Quantity::VisionMergerHiddenWidth,
                    },
                )
            })
    }

    /// # Errors
    ///
    /// Returns [`Qwen3_5ArchitectureError::QuantityPastU64`] when three times the hidden size overflows.
    pub fn query_key_value_projection_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        self.hidden_size
            .checked_mul(3)
            .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                quantity: Qwen3_5Quantity::VisionQueryKeyValueWidth,
            })
    }
}
