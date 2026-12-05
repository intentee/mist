use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;
use mist_weight_quantization_grid::weight_rows::WeightRows;

use crate::constants::ZERO_SCALE_REPLACEMENT;

#[derive(Clone, Debug, PartialEq)]
pub struct Fp8E4m3ChannelScales {
    column_count: NonZeroUsize,
    row_scales: Vec<f32>,
}

impl Fp8E4m3ChannelScales {
    #[must_use]
    pub fn of_rows(weights: &WeightRows) -> Self {
        Self {
            column_count: weights.column_count(),
            row_scales: weights
                .rows()
                .map(|row| {
                    Self::scale_of_absolute_maximum(
                        row.iter()
                            .fold(0.0_f32, |largest, weight| largest.max(weight.abs())),
                    )
                })
                .collect(),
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
    use mist_weight_quantization_grid::weight_rows::WeightRows;

    use super::Fp8E4m3ChannelScales;
    use crate::constants::ZERO_SCALE_REPLACEMENT;

    fn one_row(weights: [f32; 2]) -> WeightRows {
        WeightRows::of_whole_rows(weights.to_vec(), NonZeroUsize::MIN.saturating_add(1)).unwrap()
    }

    #[test]
    fn row_scale_is_its_largest_magnitude_over_448_rounded_to_bfloat16() {
        assert_eq!(
            Bf16Dtype
                .decode_to_f32(
                    &Fp8E4m3ChannelScales::of_rows(&one_row([0.068_847_656, -0.01])).scale_bytes()
                )
                .unwrap(),
            [0.000_153_541_56]
        );
    }

    #[test]
    fn row_of_zeros_takes_the_zero_scale_replacement() {
        assert_eq!(
            Bf16Dtype
                .decode_to_f32(&Fp8E4m3ChannelScales::of_rows(&one_row([0.0, 0.0])).scale_bytes())
                .unwrap(),
            [ZERO_SCALE_REPLACEMENT]
        );
    }

    #[test]
    fn weight_is_divided_by_the_rounded_scale_of_its_row() {
        let scales = Fp8E4m3ChannelScales::of_rows(&one_row([448.0, 1.0]));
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
}
