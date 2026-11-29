use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;

use crate::constants::FP8_E4M3_MINIMUM_NORMAL_EXPONENT;
use crate::constants::FP8_E4M3_PRODUCTS_PER_OUTPUT_PER_INSTRUCTION;
use crate::constants::FUSED_SUM_FRACTION_BITS;
use crate::constants::ZERO_TERM_ALIGNMENT_EXPONENT;
use crate::element_product_chain::ElementProductChainArithmetic;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_adder::TruncatedFusedAdder;

/// # Errors
///
/// Returns the [`MmaReferenceError`] of operands of different lengths or of a NaN code.
pub fn fp8_e4m3_mma_dot_product(
    input_codes: &[u8],
    weight_codes: &[u8],
    segment_count: NonZeroUsize,
) -> Result<f32, MmaReferenceError> {
    F8E4m3Dtype
        .decode_to_f32(input_codes)
        .zip(F8E4m3Dtype.decode_to_f32(weight_codes))
        .ok_or(MmaReferenceError::Fp8E4m3CodeNotDecodable)
        .and_then(|(inputs, weights)| {
            ElementProductChainArithmetic {
                products_per_output_per_instruction: FP8_E4M3_PRODUCTS_PER_OUTPUT_PER_INSTRUCTION,
                operand_minimum_normal_exponent: FP8_E4M3_MINIMUM_NORMAL_EXPONENT,
                fused_adder: TruncatedFusedAdder {
                    fraction_bits: FUSED_SUM_FRACTION_BITS,
                    zero_term_alignment_exponent: ZERO_TERM_ALIGNMENT_EXPONENT,
                },
            }
            .dot_product(&inputs, &weights, segment_count)
        })
}
