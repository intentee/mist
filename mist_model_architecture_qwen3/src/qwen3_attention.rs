use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_operands::DecoderLayoutDimensionOperands;

use crate::qwen3_architecture_error::Qwen3ArchitectureError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3Attention {
    pub query_heads: u64,
    pub key_value_heads: u64,
    pub head_dimension: u64,
    pub rotary_position_embedding_base: f64,
}

impl Qwen3Attention {
    /// # Errors
    ///
    /// Returns [`Qwen3ArchitectureError::DecoderLayoutInvalid`] when key-value heads times the head dimension overflows.
    pub fn key_or_value_width(&self) -> Result<u64, Qwen3ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::KeyOrValueWidth,
            left: self.key_value_heads,
            right: self.head_dimension,
        }
        .checked_product()
        .map_err(Qwen3ArchitectureError::DecoderLayoutInvalid)
    }

    /// # Errors
    ///
    /// Returns [`Qwen3ArchitectureError::DecoderLayoutInvalid`] when query heads times the head dimension overflows.
    pub fn query_width(&self) -> Result<u64, Qwen3ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::QueryWidth,
            left: self.query_heads,
            right: self.head_dimension,
        }
        .checked_product()
        .map_err(Qwen3ArchitectureError::DecoderLayoutInvalid)
    }
}
