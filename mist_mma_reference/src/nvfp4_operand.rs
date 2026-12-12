use std::iter;
use std::num::NonZeroUsize;

use mist_dtype::dtype::Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_nvfp4_seeded_operand_fixtures::packed_e2m1_values::packed_e2m1_values;

use crate::constants::BLOCK_SCALED_FUSED_SUM_FRACTION_BITS;
use crate::constants::BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT;
use crate::constants::NVFP4_BLOCKS_PER_INSTRUCTION;
use crate::constants::UE4M3_MAGNITUDE_MASK;
use crate::decoded_nvfp4_block::DecodedNvfp4Block;
use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_adder::TruncatedFusedAdder;

fn chained_sum(
    input_blocks: &[DecodedNvfp4Block],
    weight_blocks: &[DecodedNvfp4Block],
) -> Result<f32, MmaReferenceError> {
    let fused_adder = TruncatedFusedAdder {
        fraction_bits: BLOCK_SCALED_FUSED_SUM_FRACTION_BITS,
        zero_term_alignment_exponent: BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT,
    };

    input_blocks
        .chunks(NVFP4_BLOCKS_PER_INSTRUCTION)
        .zip(weight_blocks.chunks(NVFP4_BLOCKS_PER_INSTRUCTION))
        .try_fold(0.0_f32, |accumulator, (input_chunk, weight_chunk)| {
            input_chunk
                .iter()
                .zip(weight_chunk)
                .map(|(input, weight)| input.scaled_term_with(weight))
                .chain(
                    iter::repeat_n(
                        FusedTerm::zero(BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT),
                        NVFP4_BLOCKS_PER_INSTRUCTION.saturating_sub(input_chunk.len()),
                    )
                    .map(Ok),
                )
                .chain(iter::once(FusedTerm::of_accumulator(
                    accumulator,
                    BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT,
                )))
                .collect::<Result<Vec<FusedTerm>, MmaReferenceError>>()
                .and_then(|terms| fused_adder.sum(&terms))
        })
}

fn element_count(blocks: &[DecodedNvfp4Block]) -> usize {
    blocks
        .iter()
        .map(
            |DecodedNvfp4Block {
                 unscaled_element_values,
                 ..
             }| unscaled_element_values.len(),
        )
        .sum()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4Operand<'codes> {
    pub packed_codes: &'codes [u8],
    pub block_scale_codes: &'codes [u8],
}

impl Nvfp4Operand<'_> {
    /// # Errors
    ///
    /// Returns the [`MmaReferenceError`] of codes that cannot be decoded, of a block scale count other than one per block, of operands of different lengths, or of a non-finite value.
    pub fn mma_dot_product(
        self,
        weight: Self,
        segment_count: NonZeroUsize,
    ) -> Result<f32, MmaReferenceError> {
        self.decoded_blocks().and_then(|input_blocks| {
            weight.decoded_blocks().and_then(|weight_blocks| {
                let input_element_count = element_count(&input_blocks);
                let weight_element_count = element_count(&weight_blocks);
                let segment_block_count = input_blocks
                    .len()
                    .div_ceil(NVFP4_BLOCKS_PER_INSTRUCTION)
                    .div_ceil(segment_count.get())
                    .max(1)
                    .saturating_mul(NVFP4_BLOCKS_PER_INSTRUCTION);

                (input_element_count == weight_element_count)
                    .then_some(())
                    .ok_or(MmaReferenceError::OperandLengthsDiffer {
                        input_element_count,
                        weight_element_count,
                    })
                    .and_then(|()| {
                        input_blocks
                            .chunks(segment_block_count)
                            .zip(weight_blocks.chunks(segment_block_count))
                            .try_fold(0.0_f32, |sum, (input_segment, weight_segment)| {
                                chained_sum(input_segment, weight_segment)
                                    .map(|segment_sum| sum + segment_sum)
                            })
                    })
            })
        })
    }

    fn decoded_blocks(self) -> Result<Vec<DecodedNvfp4Block>, MmaReferenceError> {
        let Self {
            packed_codes,
            block_scale_codes,
        } = self;

        NonZeroUsize::try_from(Nvfp4RowBytes::block_element_count())
            .map_err(MmaReferenceError::BlockElementCountExceedsUsize)
            .and_then(|block_element_count| {
                packed_e2m1_values(packed_codes)
                    .ok_or(MmaReferenceError::E2m1CodesNotDecodable)
                    .and_then(|unscaled_element_values| {
                        F8E4m3Dtype
                            .decode_to_f32(
                                &block_scale_codes
                                    .iter()
                                    .map(|code| code & UE4M3_MAGNITUDE_MASK)
                                    .collect::<Vec<u8>>(),
                            )
                            .ok_or(MmaReferenceError::Ue4m3BlockScaleCodesNotDecodable)
                            .map(|block_scales| [unscaled_element_values, block_scales])
                    })
                    .and_then(|[unscaled_element_values, block_scales]| {
                        (block_scales.len().checked_mul(block_element_count.get())
                            == Some(unscaled_element_values.len()))
                        .then(|| {
                            unscaled_element_values
                                .chunks(block_element_count.get())
                                .zip(block_scales.iter())
                                .map(|(block_values, &scale)| DecodedNvfp4Block {
                                    unscaled_element_values: block_values.to_vec(),
                                    scale,
                                })
                                .collect()
                        })
                        .ok_or(MmaReferenceError::BlockScaleCountNotOnePerBlock {
                            element_count: unscaled_element_values.len(),
                            block_scale_count: block_scales.len(),
                        })
                    })
            })
    }
}
