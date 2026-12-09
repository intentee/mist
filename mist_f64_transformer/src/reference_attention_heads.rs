use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::reference_dimension::reference_dimension;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rotary_position_embedding::RotaryPositionEmbedding;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceAttentionHeads {
    pub rotary_position_embedding: RotaryPositionEmbedding,
    pub head_dimension: usize,
    pub key_value_head_count: usize,
    pub query_heads_per_key_value_head: usize,
    pub attention_scale: f64,
}

impl ReferenceAttentionHeads {
    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::DimensionExceedsUsize`] when a head count or dimension does not fit `usize`.
    pub fn new(
        AttentionLayout {
            heads,
            rotary_position_embedding:
                RotaryPositionEmbeddingLayout {
                    base,
                    rotated_dimensions_per_head,
                },
            ..
        }: &AttentionLayout,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            rotary_position_embedding: RotaryPositionEmbedding::new(
                *base,
                rotated_dimensions_per_head.get(),
            ),
            head_dimension: reference_dimension(heads.head_dimension)?,
            key_value_head_count: reference_dimension(heads.key_value_head_count)?,
            query_heads_per_key_value_head: usize::try_from(heads.query_heads_per_key_value_head())
                .map_err(ReferenceTransformerError::DimensionExceedsUsize)?,
            attention_scale: heads.score_scale(),
        })
    }
}
