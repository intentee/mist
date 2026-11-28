use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;

use crate::constants::FP8_E4M3_PRODUCTS_PER_INSTRUCTION;
use crate::constants::FP8_E4M3_SUBNORMAL_EXPONENT;
use crate::constants::FRACTION_BITS;
use crate::constants::ZERO_TERM_EXPONENT;
use crate::element_product_chain::ElementProductChain;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_sum::TruncatedFusedSum;

/// # Errors
///
/// Returns the [`MmaReferenceError`] of operands of different lengths or of a NaN code.
pub fn fp8_e4m3_mma_dot_product(
    input_codes: &[u8],
    weight_codes: &[u8],
) -> Result<f32, MmaReferenceError> {
    F8E4m3Dtype
        .decode_to_f32(input_codes)
        .zip(F8E4m3Dtype.decode_to_f32(weight_codes))
        .ok_or(MmaReferenceError::Fp8E4m3CodeNotDecodable)
        .and_then(|(inputs, weights)| {
            ElementProductChain {
                products_per_instruction: FP8_E4M3_PRODUCTS_PER_INSTRUCTION,
                operand_subnormal_exponent: FP8_E4M3_SUBNORMAL_EXPONENT,
                fused_sum: TruncatedFusedSum {
                    fraction_bits: FRACTION_BITS,
                    zero_term_exponent: ZERO_TERM_EXPONENT,
                },
            }
            .dot_product(&inputs, &weights)
        })
}
