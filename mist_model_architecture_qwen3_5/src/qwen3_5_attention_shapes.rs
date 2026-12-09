use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3_5AttentionShapes {
    pub query_and_gate: ProjectionShape,
    pub key_or_value: ProjectionShape,
    pub output: ProjectionShape,
    pub heads: AttentionHeadsLayout,
    pub rotary_position_embedding: RotaryPositionEmbeddingLayout,
}
