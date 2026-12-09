use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;

use crate::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleInputGeometry<TCountExpression: CountExpression> {
    pub arguments_without_buffers: DeriveDeltaRuleInputs<TCountExpression>,
    pub convolution_and_token_gates_shape: FixedLaunchShape,
    pub head_normalization_and_chunk_coefficients_shape: FixedLaunchShape,
    pub one_new_token_per_sequence_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> DeltaRuleInputGeometry<TCountExpression> {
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
}
