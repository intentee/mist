use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_operands::DecoderLayoutDimensionOperands;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;

use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_delta_net_shapes::Qwen3_5DeltaNetShapes;
use crate::qwen3_5_quantity::Qwen3_5Quantity;
use crate::qwen3_5_recurrent_state_elements::Qwen3_5RecurrentStateElements;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5LinearAttention {
    pub query_key_heads: u64,
    pub value_heads: u64,
    pub query_key_head_dimension: u64,
    pub value_head_dimension: u64,
    pub convolution_kernel_size: u64,
}

impl Qwen3_5LinearAttention {
    #[must_use]
    pub const fn l2_norm_epsilon() -> f64 {
        1e-6
    }

    /// # Errors
    ///
    /// Returns [`Qwen3_5ArchitectureError::DecoderLayoutInvalid`] for a convolution kernel size of zero or past u32 or for a linear-attention width past u64, or [`Qwen3_5ArchitectureError::QuantityPastU64`] when the state elements overflow.
    pub fn recurrent_state_elements_per_sequence_per_layer(
        &self,
    ) -> Result<Qwen3_5RecurrentStateElements, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionValue {
            dimension: DecoderLayoutDimension::ConvolutionKernelSize,
            value: self.convolution_kernel_size,
        }
        .non_zero_u32()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
        .and_then(|convolution_kernel_size| {
            self.query_or_key_width().and_then(|query_or_key_width| {
                self.value_width().and_then(|value_width| {
                    Self::convolution_channels_of_widths(query_or_key_width, value_width)
                        .and_then(|convolution_channels| {
                            convolution_channels
                                .checked_mul(
                                    u64::from(convolution_kernel_size.get()).saturating_sub(1),
                                )
                                .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                                    quantity: Qwen3_5Quantity::ConvolutionStateElementsPerLayer,
                                })
                        })
                        .and_then(|convolution_state| {
                            value_width
                                .checked_mul(self.query_key_head_dimension)
                                .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                                    quantity: Qwen3_5Quantity::DeltaRuleStateElementsPerLayer,
                                })
                                .map(|delta_rule_state| Qwen3_5RecurrentStateElements {
                                    convolution_state,
                                    delta_rule_state,
                                })
                        })
                })
            })
        })
    }

    pub(crate) fn decoder_shapes(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Result<Qwen3_5DeltaNetShapes, Qwen3_5ArchitectureError> {
        self.query_or_key_width().and_then(|query_or_key_width| {
            self.value_width().and_then(|value_width| {
                Self::convolution_channels_of_widths(query_or_key_width, value_width).and_then(
                    |convolution_channels| {
                        DecoderLayoutDimensionValue::non_zero_u32s([
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::DeltaRuleQueryKeyHeads,
                                value: self.query_key_heads,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::DeltaRuleQueryKeyHeadDimension,
                                value: self.query_key_head_dimension,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::DeltaRuleValueHeads,
                                value: self.value_heads,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::DeltaRuleValueHeadDimension,
                                value: self.value_head_dimension,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::ConvolutionKernelSize,
                                value: self.convolution_kernel_size,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::ConvolutionChannels,
                                value: convolution_channels,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::DeltaRuleValueWidth,
                                value: value_width,
                            },
                        ])
                        .and_then(
                            |[
                                query_key_head_count,
                                query_key_head_dimension,
                                value_head_count,
                                value_head_dimension,
                                convolution_kernel_size,
                                convolution_channel_count,
                                value_width,
                            ]| {
                                DeltaRuleHeadsLayout::evenly_grouped(
                                    query_key_head_count,
                                    query_key_head_dimension,
                                    value_head_count,
                                    value_head_dimension,
                                )
                                .map(|heads| {
                                    Qwen3_5DeltaNetShapes {
                                        query_key_value: ProjectionShape {
                                            input_width: hidden,
                                            output_width: convolution_channel_count,
                                        },
                                        output_gate: ProjectionShape {
                                            input_width: hidden,
                                            output_width: value_width,
                                        },
                                        per_value_head: ProjectionShape {
                                            input_width: hidden,
                                            output_width: value_head_count,
                                        },
                                        output: ProjectionShape {
                                            input_width: ProjectionInputWidth::of_columns(
                                                value_width,
                                            ),
                                            output_width: hidden.columns(),
                                        },
                                        heads,
                                        convolution_kernel_size,
                                    }
                                })
                            },
                        )
                        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
                    },
                )
            })
        })
    }

    fn convolution_channels_of_widths(
        query_or_key_width: u64,
        value_width: u64,
    ) -> Result<u64, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::ConvolutionChannels,
            left: query_or_key_width,
            right: 2,
        }
        .checked_product()
        .and_then(|query_and_key_width| {
            DecoderLayoutDimensionOperands {
                dimension: DecoderLayoutDimension::ConvolutionChannels,
                left: query_and_key_width,
                right: value_width,
            }
            .checked_sum()
        })
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
    }

    fn query_or_key_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::DeltaRuleQueryOrKeyWidth,
            left: self.query_key_heads,
            right: self.query_key_head_dimension,
        }
        .checked_product()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
    }

    fn value_width(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionOperands {
            dimension: DecoderLayoutDimension::DeltaRuleValueWidth,
            left: self.value_heads,
            right: self.value_head_dimension,
        }
        .checked_product()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
    }
}
