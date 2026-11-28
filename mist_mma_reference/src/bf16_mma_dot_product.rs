use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::constants::BF16_PRODUCTS_PER_INSTRUCTION;
use crate::constants::BF16_SUBNORMAL_EXPONENT;
use crate::constants::FRACTION_BITS;
use crate::constants::ZERO_TERM_EXPONENT;
use crate::element_product_chain::ElementProductChain;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_sum::TruncatedFusedSum;

/// # Errors
///
/// Returns the [`MmaReferenceError`] of operand bytes that are not whole BF16 values, of operands of different lengths, or of a non-finite value.
pub fn bf16_mma_dot_product(
    input_bytes: &[u8],
    weight_bytes: &[u8],
) -> Result<f32, MmaReferenceError> {
    Bf16Dtype
        .decode_to_f32(input_bytes)
        .ok_or(MmaReferenceError::OperandBytesNotWholeBf16 {
            byte_count: input_bytes.len(),
        })
        .and_then(|inputs| {
            Bf16Dtype
                .decode_to_f32(weight_bytes)
                .ok_or(MmaReferenceError::OperandBytesNotWholeBf16 {
                    byte_count: weight_bytes.len(),
                })
                .and_then(|weights| {
                    ElementProductChain {
                        products_per_instruction: BF16_PRODUCTS_PER_INSTRUCTION,
                        operand_subnormal_exponent: BF16_SUBNORMAL_EXPONENT,
                        fused_sum: TruncatedFusedSum {
                            fraction_bits: FRACTION_BITS,
                            zero_term_exponent: ZERO_TERM_EXPONENT,
                        },
                    }
                    .dot_product(&inputs, &weights)
                })
        })
}
