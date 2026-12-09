use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;

use crate::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleInputGeometry<TCountExpression: CountExpression> {
    pub arguments_without_buffers: DeriveDeltaRuleInputs<TCountExpression>,
    pub convolution_and_token_gates_shape: FixedLaunchShape,
    pub head_normalization_and_chunk_coefficients_shape: FixedLaunchShape,
    pub one_new_token_per_sequence_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> DeltaRuleInputGeometry<TCountExpression> {
    #[must_use]
    pub fn at_step_capacity(
        arguments_without_buffers: DeriveDeltaRuleInputs<TCountExpression>,
        step_capacity: &TCountExpression::RoundCounts,
    ) -> Self {
        let at_capacity = arguments_without_buffers.resolve(step_capacity);

        Self {
            arguments_without_buffers,
            convolution_and_token_gates_shape: at_capacity
                .convolution_and_token_gates
                .fixed_launch_shape(),
            head_normalization_and_chunk_coefficients_shape: at_capacity
                .head_normalization_and_chunk_coefficients
                .fixed_launch_shape(),
            one_new_token_per_sequence_shape: at_capacity.fixed_launch_shape(),
        }
    }

    pub fn round_planned_launches(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> DeltaRuleInputPlannedLaunches {
        let arguments = self.arguments_without_buffers.resolve(round_counts);

        if arguments.each_sequence_has_one_new_token() {
            DeltaRuleInputPlannedLaunches::OneNewTokenPerSequence(
                arguments.planned_launch(self.one_new_token_per_sequence_shape),
            )
        } else {
            DeltaRuleInputPlannedLaunches::ConvolutionThenChunkCoefficients {
                convolution_and_token_gates: arguments
                    .convolution_and_token_gates
                    .planned_launch(self.convolution_and_token_gates_shape),
                head_normalization_and_chunk_coefficients: arguments
                    .head_normalization_and_chunk_coefficients
                    .planned_launch(self.head_normalization_and_chunk_coefficients_shape),
            }
        }
    }

    /// Validates `arguments` at the step capacity with the shapes of this geometry, so every round the list launches fits them.
    ///
    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of the convolution and gate derivation, the chunk coefficients or their launch for one new token per sequence, whichever is invalid at the step capacity.
    pub fn validate_at_step_capacity(
        &self,
        arguments: DeriveDeltaRuleInputs<TCountExpression>,
        step_capacity: &TCountExpression::RoundCounts,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let at_capacity = arguments.resolve(step_capacity);

        at_capacity
            .convolution_and_token_gates
            .validate(self.convolution_and_token_gates_shape)
            .and_then(|()| {
                at_capacity
                    .head_normalization_and_chunk_coefficients
                    .validate()
            })
            .and_then(|()| at_capacity.validate(self.one_new_token_per_sequence_shape))
    }
}
