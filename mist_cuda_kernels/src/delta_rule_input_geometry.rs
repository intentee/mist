use crate::count_expression::CountExpression;
use crate::delta_rule_input_grids::DeltaRuleInputGrids;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::fixed_launch_shape::FixedLaunchShape;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleInputGeometry<TCountExpression: CountExpression> {
    pub arguments_without_buffers: DeriveDeltaRuleInputs<TCountExpression>,
    pub convolution_and_token_gates_shape: FixedLaunchShape,
    pub head_normalization_and_chunk_coefficients_shape: FixedLaunchShape,
    pub one_new_token_per_sequence_launch_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> DeltaRuleInputGeometry<TCountExpression> {
    pub fn round_grids(&self, round_counts: &TCountExpression::RoundCounts) -> DeltaRuleInputGrids {
        let arguments = self.arguments_without_buffers.resolve(round_counts);

        if arguments.each_sequence_has_one_new_token() {
            DeltaRuleInputGrids::OneNewTokenPerSequence(
                arguments.planned_launch(self.one_new_token_per_sequence_launch_shape),
            )
        } else {
            DeltaRuleInputGrids::ConvolutionThenChunkCoefficients {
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
