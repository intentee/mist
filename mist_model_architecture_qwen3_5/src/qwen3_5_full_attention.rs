use mist_decoder_layout::attention_heads_layout::AttentionHeadsLayout;
use mist_decoder_layout::decoder_layout_dimension::DecoderLayoutDimension;
use mist_decoder_layout::decoder_layout_dimension_operands::DecoderLayoutDimensionOperands;
use mist_decoder_layout::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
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
    /// # Errors
    ///
    /// Returns [`Qwen3_5ArchitectureError::DecoderLayoutNotDerivable`] when key-value heads times the head dimension overflows.
    pub fn key_or_value_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::KeyOrValueWidth,
            left: self.key_value_heads,
            right: self.head_dimension,
        }
        .checked_product()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutNotDerivable)
    }

    pub(crate) fn decoder_shapes(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Result<Qwen3_5AttentionShapes, Qwen3_5ArchitectureError> {
        self.key_or_value_width().and_then(|key_or_value_width| {
            DecoderLayoutDimensionOperands {
                dimension: DecoderLayoutDimension::QueryWidth,
                left: self.query_heads,
                right: self.head_dimension,
            }
            .checked_product()
            .and_then(|query_width| {
                DecoderLayoutDimensionOperands {
                    dimension: DecoderLayoutDimension::QueryAndGateWidth,
                    left: query_width,
                    right: 2,
                }
                .checked_product()
                .and_then(|query_and_gate_width| {
                    DecoderLayoutDimensionValue::layout_widths([
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::QueryAndGateWidth,
                            value: query_and_gate_width,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::KeyOrValueWidth,
                            value: key_or_value_width,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::QueryWidth,
                            value: query_width,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::QueryHeads,
                            value: self.query_heads,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::KeyValueHeads,
                            value: self.key_value_heads,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::HeadDimension,
                            value: self.head_dimension,
                        },
                        DecoderLayoutDimensionValue {
                            dimension: DecoderLayoutDimension::RotatedDimensionsPerHead,
                            value: self.rotary_position_embedding.rotated_dimensions_per_head,
                        },
                    ])
                })
            })
            .and_then(
                |[
                    query_and_gate_width,
                    key_or_value_width,
                    query_width,
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                    rotated_dimensions_per_head,
                ]| {
                    AttentionHeadsLayout::evenly_grouped(
                        query_head_count,
                        key_value_head_count,
                        head_dimension,
                    )
                    .map(|heads| Qwen3_5AttentionShapes {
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
                        heads,
                        rotary_position_embedding: RotaryPositionEmbeddingLayout {
                            base: self.rotary_position_embedding.base,
                            rotated_dimensions_per_head,
                        },
                    })
                },
            )
            .map_err(Qwen3_5ArchitectureError::DecoderLayoutNotDerivable)
        })
    }
}
