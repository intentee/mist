use crate::constants::F32_SUBNORMAL_EXPONENT;
use crate::constants::FP8_E4M3_SUBNORMAL_EXPONENT;
use crate::exact_binary::ExactBinary;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FusedTerm {
    pub value: ExactBinary,
    pub alignment_exponent: i32,
}

impl FusedTerm {
    /// # Errors
    ///
    /// Returns [`MmaReferenceError::ValueNotFinite`] for a non-finite accumulator.
    pub fn of_accumulator(
        accumulator: f32,
        zero_term_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        ExactBinary::of(f64::from(accumulator)).map(|value| Self {
            value,
            alignment_exponent: if value.significand == 0 {
                zero_term_exponent
            } else {
                value.normalized_exponent.max(F32_SUBNORMAL_EXPONENT)
            },
        })
    }

    /// # Errors
    ///
    /// Returns [`MmaReferenceError::ValueNotFinite`] for a non-finite operand.
    pub fn of_product(
        input: f32,
        weight: f32,
        operand_subnormal_exponent: i32,
        zero_term_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        let input_value = f64::from(input);
        let weight_value = f64::from(weight);

        ExactBinary::of(input_value).and_then(|input_binary| {
            ExactBinary::of(weight_value).and_then(|weight_binary| {
                ExactBinary::of(input_value * weight_value).map(|value| Self {
                    value,
                    alignment_exponent: if value.significand == 0 {
                        zero_term_exponent
                    } else {
                        input_binary
                            .normalized_exponent
                            .max(operand_subnormal_exponent)
                            .saturating_add(
                                weight_binary
                                    .normalized_exponent
                                    .max(operand_subnormal_exponent),
                            )
                    },
                })
            })
        })
    }

    /// # Errors
    ///
    /// Returns [`MmaReferenceError::ValueNotFinite`] for a non-finite block scale.
    pub fn of_scaled_block(
        block_products: &[f64],
        input_block_scale: f32,
        weight_block_scale: f32,
        zero_term_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        let input_scale = f64::from(input_block_scale);
        let weight_scale = f64::from(weight_block_scale);
        let every_product_zero = block_products.iter().all(|&product| product == 0.0);

        ExactBinary::of(input_scale).and_then(|input_scale_binary| {
            ExactBinary::of(weight_scale).and_then(|weight_scale_binary| {
                ExactBinary::of(block_products.iter().sum::<f64>() * input_scale * weight_scale)
                    .map(|value| Self {
                        value,
                        alignment_exponent: if every_product_zero
                            || input_scale_binary.significand == 0
                            || weight_scale_binary.significand == 0
                        {
                            zero_term_exponent
                        } else {
                            input_scale_binary
                                .normalized_exponent
                                .max(FP8_E4M3_SUBNORMAL_EXPONENT)
                                .saturating_add(
                                    weight_scale_binary
                                        .normalized_exponent
                                        .max(FP8_E4M3_SUBNORMAL_EXPONENT),
                                )
                        },
                    })
            })
        })
    }

    #[must_use]
    pub const fn zero(zero_term_exponent: i32) -> Self {
        Self {
            value: ExactBinary {
                significand: 0,
                unit_exponent: i32::MIN,
                normalized_exponent: i32::MIN,
            },
            alignment_exponent: zero_term_exponent,
        }
    }
}
