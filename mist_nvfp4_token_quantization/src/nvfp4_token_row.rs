use std::num::NonZeroUsize;

use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::E2M1_CODE_BITS;
use crate::nearest_e2m1_code::nearest_e2m1_code;
use crate::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use crate::nvfp4_token_quantization_error::Nvfp4TokenQuantizationError;
use crate::reciprocal_of_largest_e2m1_magnitude::reciprocal_of_largest_e2m1_magnitude;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nvfp4TokenRow {
    pub packed_codes: Vec<u8>,
    pub block_scale_codes: Vec<u8>,
}

impl Nvfp4TokenRow {
    /// # Errors
    ///
    /// Returns the [`Nvfp4TokenQuantizationError`] of a row that is not a whole number of blocks.
    pub fn quantized(
        values: &[f32],
        Nvfp4InputGlobalScale {
            global_scale,
            reciprocal_global_scale,
        }: Nvfp4InputGlobalScale,
    ) -> Result<Self, Nvfp4TokenQuantizationError> {
        let reciprocal_of_largest_magnitude = reciprocal_of_largest_e2m1_magnitude();

        NonZeroUsize::try_from(Nvfp4RowBytes::block_element_count())
            .map_err(Nvfp4TokenQuantizationError::BlockElementCountExceedsUsize)
            .and_then(|block_element_count| {
                values
                    .len()
                    .is_multiple_of(block_element_count.get())
                    .then(|| {
                        let block_scale_codes = values
                            .chunks(block_element_count.get())
                            .map(|block| {
                                F8E4m3Dtype::saturating_code_of(
                                    block
                                        .iter()
                                        .fold(0.0_f32, |absmax, value| absmax.max(value.abs()))
                                        * reciprocal_of_largest_magnitude
                                        * global_scale,
                                )
                            })
                            .collect::<Vec<u8>>();
                        let packed_codes = values
                            .chunks(block_element_count.get())
                            .zip(&block_scale_codes)
                            .flat_map(|(block, &block_scale_code)| {
                                let block_scale = F8E4m3Dtype::value_of_code(block_scale_code);
                                let element_scale = if block_scale == 0.0 {
                                    0.0
                                } else {
                                    1.0 / (block_scale * reciprocal_global_scale)
                                };

                                block
                                    .iter()
                                    .map(move |&value| nearest_e2m1_code(value * element_scale))
                            })
                            .collect::<Vec<u8>>()
                            .chunks(2)
                            .map(|codes| {
                                codes
                                    .iter()
                                    .rev()
                                    .fold(0_u8, |packed, &code| (packed << E2M1_CODE_BITS) | code)
                            })
                            .collect();

                        Self {
                            packed_codes,
                            block_scale_codes,
                        }
                    })
                    .ok_or(Nvfp4TokenQuantizationError::RowNotWholeBlocks {
                        element_count: values.len(),
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::Nvfp4TokenRow;
    use crate::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
    use crate::nvfp4_token_quantization_error::Nvfp4TokenQuantizationError;

    #[test]
    fn largest_magnitude_of_a_block_maps_to_the_largest_code_under_its_block_scale() {
        let mut values = [0.0_f32; 16];

        values[0] = -12.0;
        values[1] = 3.0;

        assert_eq!(
            Nvfp4TokenRow::quantized(&values, Nvfp4InputGlobalScale::of_global_scale(1.0)),
            Ok(Nvfp4TokenRow {
                packed_codes: [vec![0x3F], vec![0x00; 7]].concat(),
                block_scale_codes: vec![0x40],
            })
        );
    }

    #[test]
    fn block_of_zeros_takes_a_zero_scale_and_zero_codes() {
        assert_eq!(
            Nvfp4TokenRow::quantized(&[0.0; 16], Nvfp4InputGlobalScale::of_global_scale(448.0)),
            Ok(Nvfp4TokenRow {
                packed_codes: vec![0x00; 8],
                block_scale_codes: vec![0x00],
            })
        );
    }

    #[test]
    fn row_that_is_not_whole_blocks_is_rejected() {
        assert_eq!(
            Nvfp4TokenRow::quantized(&[1.0; 15], Nvfp4InputGlobalScale::of_global_scale(1.0)),
            Err(Nvfp4TokenQuantizationError::RowNotWholeBlocks { element_count: 15 })
        );
    }
}
