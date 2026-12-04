use std::num::NonZeroUsize;

use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_nvfp4_token_quantization::largest_e2m1_magnitude::largest_e2m1_magnitude;
use mist_nvfp4_token_quantization::nvfp4_global_quantization_scale::nvfp4_global_quantization_scale;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

use crate::constants::NON_FINITE_GLOBAL_SCALE_REPLACEMENT;
use crate::constants::ZERO_BLOCK_SCALE_REPLACEMENT;
use crate::nvfp4_block_weight_scales_error::Nvfp4BlockWeightScalesError;

struct BlockScale {
    code: u8,
    value: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4BlockWeightScales {
    block_element_count: NonZeroUsize,
    blocks_per_row: NonZeroUsize,
    global_scale: f32,
    global_scale_form: Nvfp4WeightGlobalScaleForm,
    block_scale_codes: Vec<u8>,
    group_scales: Vec<f32>,
}

impl Nvfp4BlockWeightScales {
    /// # Errors
    ///
    /// Returns the [`Nvfp4BlockWeightScalesError`] of columns that are not whole NVFP4 blocks or of weights that are not whole rows.
    pub fn of_rows(
        weights: &[f32],
        column_count: NonZeroUsize,
        global_scale_form: Nvfp4WeightGlobalScaleForm,
    ) -> Result<Self, Nvfp4BlockWeightScalesError> {
        let block_element_count = NonZeroUsize::try_from(Nvfp4RowBytes::block_element_count())
            .ok()
            .filter(|&block_element_count| {
                column_count.get().is_multiple_of(block_element_count.get())
            })
            .ok_or_else(|| Nvfp4BlockWeightScalesError::ColumnsNotWholeBlocks {
                column_count: column_count.get(),
            })?;

        if !weights.len().is_multiple_of(column_count.get()) {
            return Err(Nvfp4BlockWeightScalesError::WeightsNotWholeRows {
                weight_count: weights.len(),
                column_count: column_count.get(),
            });
        }

        let block_maxima: Vec<f32> = weights
            .chunks(block_element_count.get())
            .map(Self::largest_magnitude)
            .collect();
        let unclamped_global_scale = nvfp4_global_quantization_scale(
            block_maxima
                .iter()
                .fold(0.0_f32, |largest, &block_maximum| {
                    largest.max(block_maximum)
                })
                .max(f32::MIN_POSITIVE),
        );
        let finite_global_scale = if unclamped_global_scale.is_finite() {
            unclamped_global_scale
        } else {
            NON_FINITE_GLOBAL_SCALE_REPLACEMENT
        };
        let global_scale = match global_scale_form {
            Nvfp4WeightGlobalScaleForm::Bf16Scalar => Bf16Dtype::nearest_value(finite_global_scale),
            Nvfp4WeightGlobalScaleForm::F32OneElement => finite_global_scale,
        };
        let mut block_scale_codes = Vec::new();
        let mut group_scales = Vec::new();

        for block_maximum in block_maxima {
            let rounded_code = F8E4m3Dtype::saturating_code_of(
                Bf16Dtype::nearest_value(block_maximum / largest_e2m1_magnitude()) * global_scale,
            );
            let rounded_scale = F8E4m3Dtype::value_of_code(rounded_code);
            let BlockScale { code, value } = if rounded_scale == 0.0 {
                BlockScale {
                    code: F8E4m3Dtype::saturating_code_of(ZERO_BLOCK_SCALE_REPLACEMENT),
                    value: ZERO_BLOCK_SCALE_REPLACEMENT,
                }
            } else {
                BlockScale {
                    code: rounded_code,
                    value: rounded_scale,
                }
            };

            block_scale_codes.push(code);
            group_scales.push(value / global_scale);
        }

        Ok(Self {
            block_element_count,
            blocks_per_row: column_count.div_ceil(block_element_count),
            global_scale,
            global_scale_form,
            block_scale_codes,
            group_scales,
        })
    }

    #[must_use]
    pub fn block_scale_codes(&self) -> &[u8] {
        &self.block_scale_codes
    }

    #[must_use]
    pub fn global_scale_bytes(&self) -> Vec<u8> {
        self.global_scale_form
            .dtype()
            .encode_from_f32(&[self.global_scale])
    }

    #[must_use]
    pub const fn grid(&self) -> WeightQuantizationGrid<'_> {
        WeightQuantizationGrid {
            group_scales: self.group_scales.as_slice(),
            scales_per_row: self.blocks_per_row,
            columns_per_scale: self.block_element_count,
            element_format: WeightElementFormat::E2m1,
        }
    }

    fn largest_magnitude(weights: &[f32]) -> f32 {
        weights
            .iter()
            .fold(0.0_f32, |largest, weight| largest.max(weight.abs()))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
    use mist_dtype::dtype::Dtype;
    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_weight_quantization_grid::quantized_weight::QuantizedWeight;

    use super::Nvfp4BlockWeightScales;
    use crate::nvfp4_block_weight_scales_error::Nvfp4BlockWeightScalesError;

    fn two_blocks_with_largest_magnitudes(first: f32, second: f32) -> Vec<f32> {
        let mut weights = vec![0.0; 32];

        if let Some(weight) = weights.get_mut(3) {
            *weight = first;
        }
        if let Some(weight) = weights.get_mut(20) {
            *weight = -second;
        }

        weights
    }

    #[test]
    fn block_scale_rounds_its_largest_magnitude_over_six_to_bfloat16_before_the_global_scale() {
        let scales = Nvfp4BlockWeightScales::of_rows(
            &two_blocks_with_largest_magnitudes(0.421_875, 0.029_052_734),
            NonZeroUsize::new(32).unwrap(),
            Nvfp4WeightGlobalScaleForm::F32OneElement,
        )
        .unwrap();

        assert_eq!(
            (
                F32Dtype
                    .decode_to_f32(&scales.global_scale_bytes())
                    .unwrap(),
                scales.block_scale_codes()
            ),
            (vec![448.0_f32 * 6.0 / 0.421_875], &[0x7E, 0x5F][..])
        );
    }

    #[test]
    fn bfloat16_global_scale_form_rounds_the_global_scale_before_the_block_scales() {
        let scales = Nvfp4BlockWeightScales::of_rows(
            &two_blocks_with_largest_magnitudes(0.421_875, 0.029_052_734),
            NonZeroUsize::new(32).unwrap(),
            Nvfp4WeightGlobalScaleForm::Bf16Scalar,
        )
        .unwrap();

        assert_eq!(
            Bf16Dtype
                .decode_to_f32(&scales.global_scale_bytes())
                .unwrap(),
            [6368.0]
        );
    }

    #[test]
    fn columns_that_are_not_whole_blocks_are_rejected() {
        assert!(matches!(
            Nvfp4BlockWeightScales::of_rows(
                &[0.0; 24],
                NonZeroUsize::new(24).unwrap(),
                Nvfp4WeightGlobalScaleForm::F32OneElement
            ),
            Err(Nvfp4BlockWeightScalesError::ColumnsNotWholeBlocks { column_count: 24 })
        ));
    }

    #[test]
    fn weight_divided_by_its_block_scale_over_the_global_scale_rounds_to_the_nearest_element() {
        let scales = Nvfp4BlockWeightScales::of_rows(
            &two_blocks_with_largest_magnitudes(6.0, 3.0),
            NonZeroUsize::new(32).unwrap(),
            Nvfp4WeightGlobalScaleForm::F32OneElement,
        )
        .unwrap();
        let grid = scales.grid();

        assert_eq!(
            [
                grid.quantized(0, 1, 1.2),
                grid.quantized(0, 17, -2.6),
                grid.quantized(0, 32, 1.0),
                grid.quantized(1, 0, 1.0)
            ],
            [
                Some(QuantizedWeight {
                    code: 0x2,
                    dequantized_value: 1.0
                }),
                Some(QuantizedWeight {
                    code: 0xF,
                    dequantized_value: -3.0
                }),
                None,
                None
            ]
        );
    }

    #[test]
    fn weights_that_are_not_whole_rows_are_rejected() {
        assert!(matches!(
            Nvfp4BlockWeightScales::of_rows(
                &[0.0; 48],
                NonZeroUsize::new(32).unwrap(),
                Nvfp4WeightGlobalScaleForm::F32OneElement
            ),
            Err(Nvfp4BlockWeightScalesError::WeightsNotWholeRows {
                weight_count: 48,
                column_count: 32
            })
        ));
    }

    #[test]
    fn zero_block_scale_is_replaced_and_zero_weights_keep_a_unit_global_scale() {
        let scales = Nvfp4BlockWeightScales::of_rows(
            &[0.0; 16],
            NonZeroUsize::new(16).unwrap(),
            Nvfp4WeightGlobalScaleForm::F32OneElement,
        )
        .unwrap();

        assert_eq!(
            (
                F32Dtype
                    .decode_to_f32(&scales.global_scale_bytes())
                    .unwrap(),
                scales.block_scale_codes()
            ),
            (vec![1.0], &[0x20][..])
        );
    }
}
