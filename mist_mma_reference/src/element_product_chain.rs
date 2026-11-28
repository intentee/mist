use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;
use crate::truncated_fused_sum::TruncatedFusedSum;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ElementProductChain {
    pub products_per_instruction: usize,
    pub operand_subnormal_exponent: i32,
    pub fused_sum: TruncatedFusedSum,
}

impl ElementProductChain {
    /// # Errors
    ///
    /// Returns the [`MmaReferenceError`] of operands of different lengths or of a non-finite value.
    pub fn dot_product(self, inputs: &[f32], weights: &[f32]) -> Result<f32, MmaReferenceError> {
        let zero_term_exponent = self.fused_sum.zero_term_exponent;

        (inputs.len() == weights.len())
            .then_some(())
            .ok_or(MmaReferenceError::OperandLengthsDiffer {
                input_element_count: inputs.len(),
                weight_element_count: weights.len(),
            })
            .and_then(|()| {
                inputs
                    .chunks(self.products_per_instruction)
                    .zip(weights.chunks(self.products_per_instruction))
                    .try_fold(0.0_f32, |accumulator, (input_chunk, weight_chunk)| {
                        input_chunk
                            .iter()
                            .zip(weight_chunk)
                            .map(|(&input, &weight)| {
                                FusedTerm::of_product(
                                    input,
                                    weight,
                                    self.operand_subnormal_exponent,
                                    zero_term_exponent,
                                )
                            })
                            .chain(
                                std::iter::repeat_n(
                                    FusedTerm::zero(zero_term_exponent),
                                    self.products_per_instruction
                                        .saturating_sub(input_chunk.len()),
                                )
                                .map(Ok),
                            )
                            .chain(std::iter::once(FusedTerm::of_accumulator(
                                accumulator,
                                zero_term_exponent,
                            )))
                            .collect::<Result<Vec<FusedTerm>, MmaReferenceError>>()
                            .and_then(|terms| self.fused_sum.sum(&terms))
                    })
            })
    }
}
