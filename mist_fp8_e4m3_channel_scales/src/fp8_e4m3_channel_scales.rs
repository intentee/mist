use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

use crate::constants::ZERO_SCALE_REPLACEMENT;
use crate::fp8_e4m3_channel_scales_error::Fp8E4m3ChannelScalesError;

#[derive(Clone, Debug, PartialEq)]
pub struct Fp8E4m3ChannelScales {
    column_count: NonZeroUsize,
    row_scales: Vec<f32>,
}

impl Fp8E4m3ChannelScales {
    /// # Errors
    ///
    /// Returns [`Fp8E4m3ChannelScalesError::WeightsNotWholeRows`] when the weights are not whole rows of the columns.
    pub fn of_rows(
        weights: &[f32],
        column_count: NonZeroUsize,
    ) -> Result<Self, Fp8E4m3ChannelScalesError> {
        let rows = weights.chunks_exact(column_count.get());

        if rows.remainder().is_empty() {
            Ok(Self {
                column_count,
                row_scales: rows
                    .map(|row| {
                        Self::scale_of_absolute_maximum(
                            row.iter()
                                .fold(0.0_f32, |largest, weight| largest.max(weight.abs())),
                        )
                    })
                    .collect(),
            })
        } else {
            Err(Fp8E4m3ChannelScalesError::WeightsNotWholeRows {
                weight_count: weights.len(),
                column_count: column_count.get(),
            })
        }
    }

    #[must_use]
    pub const fn grid(&self) -> WeightQuantizationGrid<'_> {
        WeightQuantizationGrid {
            group_scales: self.row_scales.as_slice(),
            scales_per_row: NonZeroUsize::MIN,
            columns_per_scale: self.column_count,
            element_format: WeightElementFormat::Fp8E4m3,
        }
    }

    #[must_use]
    pub fn scale_bytes(&self) -> Vec<u8> {
        Bf16Dtype.encode_from_f32(&self.row_scales)
    }

    #[must_use]
    pub fn scale_of_absolute_maximum(absolute_maximum: f32) -> f32 {
        let scale =
            Bf16Dtype::nearest_value(absolute_maximum / F8E4m3Dtype::max_finite_magnitude());

        if scale == 0.0 {
            ZERO_SCALE_REPLACEMENT
        } else {
            scale
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_dtype::dtype::Dtype;
    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
    use mist_weight_quantization_grid::quantized_weight::QuantizedWeight;

    use super::Fp8E4m3ChannelScales;
    use crate::constants::ZERO_SCALE_REPLACEMENT;
    use crate::fp8_e4m3_channel_scales_error::Fp8E4m3ChannelScalesError;

    fn two_columns() -> NonZeroUsize {
        NonZeroUsize::new(2).unwrap()
    }

    #[test]
    fn row_scale_is_its_largest_magnitude_over_448_rounded_to_bfloat16() {
        assert_eq!(
            Bf16Dtype
                .decode_to_f32(
                    &Fp8E4m3ChannelScales::of_rows(&[0.068_847_656, -0.01], two_columns())
                        .unwrap()
                        .scale_bytes()
                )
                .unwrap(),
            [0.000_153_541_56]
        );
    }

    #[test]
    fn row_of_zeros_takes_the_zero_scale_replacement() {
        assert_eq!(
            Bf16Dtype
                .decode_to_f32(
                    &Fp8E4m3ChannelScales::of_rows(&[0.0, 0.0], two_columns())
                        .unwrap()
                        .scale_bytes()
                )
                .unwrap(),
            [ZERO_SCALE_REPLACEMENT]
        );
    }

    #[test]
    fn weight_is_divided_by_the_rounded_scale_of_its_row() {
        let scales = Fp8E4m3ChannelScales::of_rows(&[448.0, 1.0], two_columns()).unwrap();
        let grid = scales.grid();

        assert_eq!(
            [grid.quantized(0, 1, -224.0), grid.quantized(1, 0, 1.0)],
            [
                Some(QuantizedWeight {
                    code: 0xF6,
                    dequantized_value: -224.0
                }),
                None
            ]
        );
    }

    #[test]
    fn weights_that_are_not_whole_rows_are_rejected() {
        assert!(matches!(
            Fp8E4m3ChannelScales::of_rows(&[1.0, 2.0, 3.0], two_columns()),
            Err(Fp8E4m3ChannelScalesError::WeightsNotWholeRows {
                weight_count: 3,
                column_count: 2
            })
        ));
    }
}
