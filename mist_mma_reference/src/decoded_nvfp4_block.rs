use crate::constants::BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT;
use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedNvfp4Block {
    pub unscaled_element_values: Vec<f32>,
    pub scale: f32,
}

impl DecodedNvfp4Block {
    pub(crate) fn scaled_term_with(
        &self,
        Self {
            unscaled_element_values: weight_values,
            scale: weight_scale,
        }: &Self,
    ) -> Result<FusedTerm, MmaReferenceError> {
        let Self {
            unscaled_element_values: input_values,
            scale: input_scale,
        } = self;

        FusedTerm::of_scaled_block_product(
            &input_values
                .iter()
                .zip(weight_values)
                .map(|(&input, &weight)| f64::from(input) * f64::from(weight))
                .collect::<Vec<f64>>(),
            *input_scale,
            *weight_scale,
            BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT,
        )
    }
}
