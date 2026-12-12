use std::iter;
use std::num::NonZeroUsize;

use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_adder::TruncatedFusedAdder;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ElementProductChainArithmetic {
    pub products_per_output_per_instruction: usize,
    pub operand_minimum_normal_exponent: i32,
    pub fused_adder: TruncatedFusedAdder,
}

impl ElementProductChainArithmetic {
    /// # Errors
    ///
    /// Returns the [`MmaReferenceError`] of operands of different lengths or of a non-finite value.
    pub fn dot_product(
        self,
        inputs: &[f32],
        weights: &[f32],
        segment_count: NonZeroUsize,
    ) -> Result<f32, MmaReferenceError> {
        let segment_element_count = inputs
            .len()
            .div_ceil(self.products_per_output_per_instruction)
            .div_ceil(segment_count.get())
            .max(1)
            .saturating_mul(self.products_per_output_per_instruction);

        (inputs.len() == weights.len())
            .then_some(())
            .ok_or(MmaReferenceError::OperandLengthsDiffer {
                input_element_count: inputs.len(),
                weight_element_count: weights.len(),
            })
            .and_then(|()| {
                inputs
                    .chunks(segment_element_count)
                    .zip(weights.chunks(segment_element_count))
                    .try_fold(0.0_f32, |sum, (input_segment, weight_segment)| {
                        self.chained_sum(input_segment, weight_segment)
                            .map(|segment_sum| sum + segment_sum)
                    })
            })
    }

    fn chained_sum(self, inputs: &[f32], weights: &[f32]) -> Result<f32, MmaReferenceError> {
        let zero_term_alignment_exponent = self.fused_adder.zero_term_alignment_exponent;

        inputs
            .chunks(self.products_per_output_per_instruction)
            .zip(weights.chunks(self.products_per_output_per_instruction))
            .try_fold(0.0_f32, |accumulator, (input_chunk, weight_chunk)| {
                input_chunk
                    .iter()
                    .zip(weight_chunk)
                    .map(|(&input, &weight)| {
                        FusedTerm::of_product(
                            input,
                            weight,
                            self.operand_minimum_normal_exponent,
                            zero_term_alignment_exponent,
                        )
                    })
                    .chain(
                        iter::repeat_n(
                            FusedTerm::zero(zero_term_alignment_exponent),
                            self.products_per_output_per_instruction
                                .saturating_sub(input_chunk.len()),
                        )
                        .map(Ok),
                    )
                    .chain(iter::once(FusedTerm::of_accumulator(
                        accumulator,
                        zero_term_alignment_exponent,
                    )))
                    .collect::<Result<Vec<FusedTerm>, MmaReferenceError>>()
                    .and_then(|terms| self.fused_adder.sum(&terms))
            })
    }
}
