use crate::count_expression::CountExpression;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::fixed_launch_shape::FixedLaunchShape;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleInputLaunches<TCountExpression: CountExpression> {
    pub arguments: DeriveDeltaRuleInputs<TCountExpression>,
    pub convolution_and_token_gates_shape: FixedLaunchShape,
    pub head_normalization_and_chunk_coefficients_shape: FixedLaunchShape,
    pub one_new_token_per_sequence_launch_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> DeltaRuleInputLaunches<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        let arguments = self.arguments.resolve(counts);

        if arguments.each_sequence_has_one_new_token() {
            kernels.launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                &arguments,
                arguments.planned_launch(self.one_new_token_per_sequence_launch_shape),
            )
        } else {
            kernels
                .launch_convolve_channels_and_derive_token_gates(
                    &arguments.convolution_and_token_gates,
                    arguments
                        .convolution_and_token_gates
                        .planned_launch(self.convolution_and_token_gates_shape),
                )
                .and_then(|()| {
                    kernels.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                        &arguments.head_normalization_and_chunk_coefficients,
                        arguments
                            .head_normalization_and_chunk_coefficients
                            .planned_launch(self.head_normalization_and_chunk_coefficients_shape),
                    )
                })
        }
    }
}
