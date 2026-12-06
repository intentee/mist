use mist_decoder_layout::attention_heads_layout::AttentionHeadsLayout;
use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::qwen3_5_attention_shapes::Qwen3_5AttentionShapes;
use crate::qwen3_5_rotary_position_embedding::Qwen3_5RotaryPositionEmbedding;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3_5FullAttention {
    pub query_heads: u64,
    pub key_value_heads: u64,
    pub head_dimension: u64,
    pub rotary_position_embedding: Qwen3_5RotaryPositionEmbedding,
}

impl Qwen3_5FullAttention {
    #[must_use]
    pub const fn checked_key_or_value_width(&self) -> Option<u64> {
        self.key_value_heads.checked_mul(self.head_dimension)
    }

    #[must_use]
    pub fn checked_query_and_gate_projection_width(&self) -> Option<u64> {
        self.checked_query_width()
            .and_then(|query_width| query_width.checked_mul(2))
    }

    #[must_use]
    pub const fn checked_query_width(&self) -> Option<u64> {
        self.query_heads.checked_mul(self.head_dimension)
    }

    pub(crate) fn checked_decoder_shapes(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Option<Qwen3_5AttentionShapes> {
        checked_layout_dimensions([
            self.checked_query_and_gate_projection_width(),
            self.checked_key_or_value_width(),
            self.checked_query_width(),
            Some(self.query_heads),
            Some(self.key_value_heads),
            Some(self.head_dimension),
            Some(self.rotary_position_embedding.rotated_dimensions_per_head),
        ])
        .map(
            |[
                query_and_gate_width,
                key_or_value_width,
                query_width,
                query_head_count,
                key_value_head_count,
                head_dimension,
                rotated_dimensions_per_head,
            ]| Qwen3_5AttentionShapes {
                query_and_gate: ProjectionShape {
                    input_width: hidden,
                    output_width: query_and_gate_width,
                },
                key_or_value: ProjectionShape {
                    input_width: hidden,
                    output_width: key_or_value_width,
                },
                output: ProjectionShape {
                    input_width: ProjectionInputWidth::of_columns(query_width),
                    output_width: hidden.columns(),
                },
                heads: AttentionHeadsLayout {
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                },
                rotary_position_embedding: RotaryPositionEmbeddingLayout {
                    base: self.rotary_position_embedding.base,
                    rotated_dimensions_per_head,
                },
            },
        )
        .filter(|Qwen3_5AttentionShapes { heads, .. }| heads.groups_query_heads_evenly())
    }
}
