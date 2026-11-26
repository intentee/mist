use std::num::NonZeroU32;

use mist_decoder_layout::projection_shape::ProjectionShape;

use crate::qwen3_5_attention_shapes::Qwen3_5AttentionShapes;
use crate::qwen3_5_delta_net_shapes::Qwen3_5DeltaNetShapes;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3_5DecoderShapes {
    pub embedding_row_count: NonZeroU32,
    pub hidden_width: NonZeroU32,
    pub mlp_expansion: ProjectionShape,
    pub mlp_contraction: ProjectionShape,
    pub attention: Qwen3_5AttentionShapes,
    pub delta_net: Qwen3_5DeltaNetShapes,
}
