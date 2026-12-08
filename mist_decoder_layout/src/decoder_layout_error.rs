use std::num::NonZeroU32;

use thiserror::Error;

use crate::decoder_layout_dimension::DecoderLayoutDimension;

#[derive(Debug, Error)]
pub enum DecoderLayoutError {
    #[error("{dimension:?} is {value}, past u32")]
    DimensionPastU32 {
        dimension: DecoderLayoutDimension,
        value: u64,
    },
    #[error("{dimension:?} overflows u64")]
    DimensionPastU64 { dimension: DecoderLayoutDimension },
    #[error("{dimension:?} is zero")]
    DimensionZero { dimension: DecoderLayoutDimension },
    #[error(
        "NVFP4 projection {module_name} reads {columns} columns, not whole blocks of {block_element_count}"
    )]
    Nvfp4ProjectionInputNotWholeBlocks {
        module_name: String,
        columns: NonZeroU32,
        block_element_count: NonZeroU32,
    },
    #[error(
        "{query_head_count} query heads do not group evenly over {key_value_head_count} key-value heads"
    )]
    QueryHeadsNotGroupedEvenly {
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
    },
    #[error(
        "{value_head_count} value heads do not group evenly over {query_key_head_count} query-key heads"
    )]
    ValueHeadsNotGroupedEvenly {
        value_head_count: NonZeroU32,
        query_key_head_count: NonZeroU32,
    },
}
