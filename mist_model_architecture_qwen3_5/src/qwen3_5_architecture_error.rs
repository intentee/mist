use std::num::NonZeroU32;

use thiserror::Error;

use mist_decoder_layout::decoder_layout_dimension::DecoderLayoutDimension;
use mist_decoder_layout::decoder_layout_error::DecoderLayoutError;

use crate::qwen3_5_quantity::Qwen3_5Quantity;

#[derive(Debug, Error)]
pub enum Qwen3_5ArchitectureError {
    #[error("the convolution kernel size is zero, so the convolution state holds no history")]
    ConvolutionKernelSizeZero,
    #[error("the decoder layout cannot be derived")]
    DecoderLayoutNotDerivable(#[source] DecoderLayoutError),
    #[error("{experts_per_token} experts per token exceed the {expert_count} experts")]
    ExpertsPerTokenPastExpertCount {
        experts_per_token: NonZeroU32,
        expert_count: NonZeroU32,
    },
    #[error(
        "the {dimension:?} of {columns} expert input columns is not whole NVFP4 blocks of {block_element_count}"
    )]
    Nvfp4ExpertInputNotWholeBlocks {
        dimension: DecoderLayoutDimension,
        columns: NonZeroU32,
        block_element_count: NonZeroU32,
    },
    #[error("{quantity:?} overflows u64")]
    QuantityPastU64 { quantity: Qwen3_5Quantity },
}
