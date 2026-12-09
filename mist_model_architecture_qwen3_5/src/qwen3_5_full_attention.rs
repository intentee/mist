use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_operands::DecoderLayoutDimensionOperands;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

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
    /// Returns [`Qwen3_5ArchitectureError::DecoderLayoutInvalid`] when key-value heads times the head dimension overflows.
    pub fn key_or_value_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::KeyOrValueWidth,
            left: self.key_value_heads,
            right: self.head_dimension,
        }
        .checked_product()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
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
                    DecoderLayoutDimensionValue::non_zero_u32s([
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
                    ])
                })
            })
            .and_then(
                |[
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                    rotated_dimensions_per_head,
                    query_and_gate_width,
                    key_or_value_width,
                    query_width,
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
            .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
        })
    }
}
