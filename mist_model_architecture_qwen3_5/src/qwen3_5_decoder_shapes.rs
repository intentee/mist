use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;

use crate::qwen3_5_attention_shapes::Qwen3_5AttentionShapes;
use crate::qwen3_5_delta_net_shapes::Qwen3_5DeltaNetShapes;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3_5DecoderShapes {
    pub embedding_row_count: NonZeroU32,
    pub hidden: ProjectionInputWidth,
    pub attention: Qwen3_5AttentionShapes,
    pub delta_net: Qwen3_5DeltaNetShapes,
}
