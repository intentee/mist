use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;
use mist_decoder_layout::projection_shape::ProjectionShape;

use crate::qwen3_5_delta_net_shapes::Qwen3_5DeltaNetShapes;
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
    pub fn checked_convolution_channels(&self) -> Option<u64> {
        self.checked_query_or_key_width()
            .and_then(|query_or_key_width| query_or_key_width.checked_mul(2))
            .and_then(|query_and_key_width| {
                self.checked_value_width()
                    .and_then(|value_width| query_and_key_width.checked_add(value_width))
            })
    }

    #[must_use]
    pub fn checked_convolution_state_elements_per_sequence_per_layer(&self) -> Option<u64> {
        self.convolution_kernel_size
            .checked_sub(1)
            .and_then(|history_tokens| {
                self.checked_convolution_channels()
                    .and_then(|channels| channels.checked_mul(history_tokens))
            })
    }

    #[must_use]
    pub fn checked_delta_rule_state_elements_per_sequence_per_layer(&self) -> Option<u64> {
        self.checked_value_width()
            .and_then(|value_width| value_width.checked_mul(self.query_key_head_dimension))
    }

    #[must_use]
    pub const fn checked_query_or_key_width(&self) -> Option<u64> {
        self.query_key_heads
            .checked_mul(self.query_key_head_dimension)
    }

    #[must_use]
    pub const fn checked_value_width(&self) -> Option<u64> {
        self.value_heads.checked_mul(self.value_head_dimension)
    }

    #[must_use]
    pub const fn l2_norm_epsilon() -> f64 {
        1e-6
    }

    pub(crate) fn checked_decoder_shapes(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Option<Qwen3_5DeltaNetShapes> {
        checked_layout_dimensions([
            self.checked_convolution_channels(),
            self.checked_value_width(),
            Some(self.query_key_heads),
            Some(self.query_key_head_dimension),
            Some(self.value_heads),
            Some(self.value_head_dimension),
            Some(self.convolution_kernel_size),
        ])
        .map(
            |[
                convolution_channel_count,
                value_width,
                query_key_head_count,
                query_key_head_dimension,
                value_head_count,
                value_head_dimension,
                convolution_kernel_size,
            ]| Qwen3_5DeltaNetShapes {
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
                    input_width: ProjectionInputWidth::of_columns(value_width),
                    output_width: hidden.columns(),
                },
                heads: DeltaRuleHeadsLayout {
                    query_key_head_count,
                    query_key_head_dimension,
                    value_head_count,
                    value_head_dimension,
                },
                convolution_kernel_size,
            },
        )
        .filter(|Qwen3_5DeltaNetShapes { heads, .. }| heads.groups_value_heads_evenly())
    }
}
