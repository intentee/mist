use crate::constants::BLOCK_SCALED_FRACTION_BITS;
use crate::constants::BLOCK_SCALED_ZERO_TERM_EXPONENT;
use crate::constants::NVFP4_BLOCKS_PER_INSTRUCTION;
use crate::decoded_nvfp4_block::DecodedNvfp4Block;
use crate::decoded_nvfp4_blocks::decoded_nvfp4_blocks;
use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;
use crate::nvfp4_operand::Nvfp4Operand;
use crate::truncated_fused_sum::TruncatedFusedSum;

fn element_count(blocks: &[DecodedNvfp4Block]) -> usize {
    blocks.iter().map(|block| block.element_values.len()).sum()
}

fn scaled_block_term(
    input: &DecodedNvfp4Block,
    weight: &DecodedNvfp4Block,
) -> Result<FusedTerm, MmaReferenceError> {
    FusedTerm::of_scaled_block(
        &input
            .element_values
            .iter()
            .zip(&weight.element_values)
            .map(|(&input, &weight)| f64::from(input) * f64::from(weight))
            .collect::<Vec<f64>>(),
        input.scale,
        weight.scale,
        BLOCK_SCALED_ZERO_TERM_EXPONENT,
    )
}

/// # Errors
///
/// Returns the [`MmaReferenceError`] of codes that cannot be decoded, of a block scale count other than one per block, of operands of different lengths, or of a non-finite value.
pub fn nvfp4_mma_dot_product(
    input: Nvfp4Operand<'_>,
    weight: Nvfp4Operand<'_>,
) -> Result<f32, MmaReferenceError> {
    let fused_sum = TruncatedFusedSum {
        fraction_bits: BLOCK_SCALED_FRACTION_BITS,
        zero_term_exponent: BLOCK_SCALED_ZERO_TERM_EXPONENT,
    };

    decoded_nvfp4_blocks(input).and_then(|input_blocks| {
        decoded_nvfp4_blocks(weight).and_then(|weight_blocks| {
            let input_element_count = element_count(&input_blocks);
            let weight_element_count = element_count(&weight_blocks);

            (input_element_count == weight_element_count)
                .then_some(())
                .ok_or(MmaReferenceError::OperandLengthsDiffer {
                    input_element_count,
                    weight_element_count,
                })
                .and_then(|()| {
                    input_blocks
                        .chunks(NVFP4_BLOCKS_PER_INSTRUCTION)
                        .zip(weight_blocks.chunks(NVFP4_BLOCKS_PER_INSTRUCTION))
                        .try_fold(0.0_f32, |accumulator, (input_chunk, weight_chunk)| {
                            input_chunk
                                .iter()
                                .zip(weight_chunk)
                                .map(|(input, weight)| scaled_block_term(input, weight))
                                .chain(
                                    std::iter::repeat_n(
                                        FusedTerm::zero(BLOCK_SCALED_ZERO_TERM_EXPONENT),
                                        NVFP4_BLOCKS_PER_INSTRUCTION
                                            .saturating_sub(input_chunk.len()),
                                    )
                                    .map(Ok),
                                )
                                .chain(std::iter::once(FusedTerm::of_accumulator(
                                    accumulator,
                                    BLOCK_SCALED_ZERO_TERM_EXPONENT,
                                )))
                                .collect::<Result<Vec<FusedTerm>, MmaReferenceError>>()
                                .and_then(|terms| fused_sum.sum(&terms))
                        })
                })
        })
    })
}
