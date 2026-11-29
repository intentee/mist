use crate::constants::F32_MINIMUM_NORMAL_EXPONENT;
use crate::constants::FP8_E4M3_MINIMUM_NORMAL_EXPONENT;
use crate::exact_binary_value::ExactBinaryValue;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FusedTerm {
    pub value: ExactBinaryValue,
    pub term_alignment_exponent: i32,
}

impl FusedTerm {
    /// # Errors
    ///
    /// Returns [`MmaReferenceError::IncomingAccumulatorNotFinite`] for a non-finite accumulator.
    pub fn of_accumulator(
        accumulator: f32,
        zero_term_alignment_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        ExactBinaryValue::of(f64::from(accumulator))
            .ok_or(MmaReferenceError::IncomingAccumulatorNotFinite { accumulator })
            .map(|value| Self {
                value,
                term_alignment_exponent: if value.significand == 0 {
                    zero_term_alignment_exponent
                } else {
                    value.ieee_exponent.max(F32_MINIMUM_NORMAL_EXPONENT)
                },
            })
    }

    /// # Errors
    ///
    /// Returns the [`MmaReferenceError`] of a non-finite input or weight element or element product.
    pub fn of_product(
        input: f32,
        weight: f32,
        operand_minimum_normal_exponent: i32,
        zero_term_alignment_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        let input_value = f64::from(input);
        let weight_value = f64::from(weight);

        ExactBinaryValue::of(input_value)
            .ok_or(MmaReferenceError::InputElementNotFinite { value: input })
            .and_then(
                |ExactBinaryValue {
                     ieee_exponent: input_normalized_exponent,
                     ..
                 }| {
                    ExactBinaryValue::of(weight_value)
                        .ok_or(MmaReferenceError::WeightElementNotFinite { value: weight })
                        .and_then(
                            |ExactBinaryValue {
                                 ieee_exponent: weight_normalized_exponent,
                                 ..
                             }| {
                                ExactBinaryValue::of(input_value * weight_value)
                                    .ok_or(MmaReferenceError::ElementProductNotFinite {
                                        input,
                                        weight,
                                    })
                                    .map(|value| Self {
                                        value,
                                        term_alignment_exponent: if value.significand == 0 {
                                            zero_term_alignment_exponent
                                        } else {
                                            input_normalized_exponent
                                                .max(operand_minimum_normal_exponent)
                                                .saturating_add(
                                                    weight_normalized_exponent
                                                        .max(operand_minimum_normal_exponent),
                                                )
                                        },
                                    })
                            },
                        )
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`MmaReferenceError`] of a non-finite input or weight block scale or scaled block product.
    pub fn of_scaled_block_product(
        block_products: &[f64],
        input_block_scale: f32,
        weight_block_scale: f32,
        zero_term_alignment_exponent: i32,
    ) -> Result<Self, MmaReferenceError> {
        let input_scale = f64::from(input_block_scale);
        let weight_scale = f64::from(weight_block_scale);
        let every_product_zero = block_products.iter().all(|&product| product == 0.0);

        ExactBinaryValue::of(input_scale)
            .ok_or(MmaReferenceError::InputBlockScaleNotFinite {
                scale: input_block_scale,
            })
            .and_then(
                |ExactBinaryValue {
                     significand: input_scale_significand,
                     ieee_exponent: input_scale_normalized_exponent,
                     ..
                 }| {
                    ExactBinaryValue::of(weight_scale)
                        .ok_or(MmaReferenceError::WeightBlockScaleNotFinite {
                            scale: weight_block_scale,
                        })
                        .and_then(
                            |ExactBinaryValue {
                                 significand: weight_scale_significand,
                                 ieee_exponent: weight_scale_normalized_exponent,
                                 ..
                             }| {
                                ExactBinaryValue::of(
                                    block_products.iter().sum::<f64>() * input_scale * weight_scale,
                                )
                                .ok_or(MmaReferenceError::ScaledBlockProductNotFinite {
                                    input_block_scale,
                                    weight_block_scale,
                                })
                                .map(|value| Self {
                                    value,
                                    term_alignment_exponent: if every_product_zero
                                        || input_scale_significand == 0
                                        || weight_scale_significand == 0
                                    {
                                        zero_term_alignment_exponent
                                    } else {
                                        input_scale_normalized_exponent
                                            .max(FP8_E4M3_MINIMUM_NORMAL_EXPONENT)
                                            .saturating_add(
                                                weight_scale_normalized_exponent
                                                    .max(FP8_E4M3_MINIMUM_NORMAL_EXPONENT),
                                            )
                                    },
                                })
                            },
                        )
                },
            )
    }

    #[must_use]
    pub const fn zero(zero_term_alignment_exponent: i32) -> Self {
        Self {
            value: ExactBinaryValue {
                significand: 0,
                ulp_exponent: i32::MIN,
                ieee_exponent: i32::MIN,
            },
            term_alignment_exponent: zero_term_alignment_exponent,
        }
    }
}
