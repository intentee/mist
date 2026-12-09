use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3DecoderShapes {
    pub embedding_row_count: NonZeroU32,
    pub hidden_width: NonZeroU32,
    pub mlp_expansion: ProjectionShape,
    pub mlp_contraction: ProjectionShape,
    pub attention_query: ProjectionShape,
    pub attention_key_or_value: ProjectionShape,
    pub attention_output: ProjectionShape,
    pub attention_heads: AttentionHeadsLayout,
    pub rotary_position_embedding: RotaryPositionEmbeddingLayout,
}
