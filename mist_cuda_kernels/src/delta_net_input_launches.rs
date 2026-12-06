use crate::convolve_delta_net_inputs_and_derive_chunk_coefficients::ConvolveDeltaNetInputsAndDeriveChunkCoefficients;
use crate::count_expression::CountExpression;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;

#[derive(Clone, Copy, Debug)]
pub struct DeltaNetInputLaunches<TCountExpression: CountExpression> {
    pub arguments: ConvolveDeltaNetInputsAndDeriveChunkCoefficients<TCountExpression>,
    pub convolution_and_token_gates_shape: FixedLaunchShape,
    pub chunk_coefficients_shape: FixedLaunchShape,
    pub one_new_token_per_sequence_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> DeltaNetInputLaunches<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        let arguments = self.arguments.resolve(counts);

        if arguments.holds_one_new_token_per_sequence() {
            kernels.launch_convolve_delta_net_inputs_and_derive_chunk_coefficients_of_one_new_token_per_sequence(
                &arguments,
                arguments.planned_launch(self.one_new_token_per_sequence_shape),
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
                        &arguments.chunk_coefficients,
                        arguments
                            .chunk_coefficients
                            .planned_launch(self.chunk_coefficients_shape),
                    )
                })
        }
    }
}
