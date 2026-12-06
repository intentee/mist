use crate::count_expression::CountExpression;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_input_grids::DeltaRuleInputGrids;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::kernel_launch::KernelLaunch;
use crate::round_grids::RoundGrids;

#[derive(Clone, Debug)]
pub enum KernelLaunchListEntry<TCountExpression: CountExpression> {
    DeltaRuleInputs {
        arguments: Box<DeriveDeltaRuleInputs<TCountExpression>>,
        geometry: usize,
    },
    Single {
        launch: Box<KernelLaunch<TCountExpression>>,
        geometry: usize,
    },
}

impl<TCountExpression: CountExpression> KernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        round_counts: &TCountExpression::RoundCounts,
        RoundGrids {
            delta_rule_inputs,
            launches,
        }: &RoundGrids,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::DeltaRuleInputs {
                arguments,
                geometry,
            } => delta_rule_inputs
                .get(*geometry)
                .copied()
                .ok_or(CudaKernelsError::DeltaRuleInputGeometryNotInRoundGrids {
                    geometry: *geometry,
                })
                .and_then(|grids| {
                    let arguments = arguments.resolve(round_counts);

                    match grids {
                        DeltaRuleInputGrids::ConvolutionThenChunkCoefficients {
                            convolution_and_token_gates,
                            head_normalization_and_chunk_coefficients,
                        } => kernels
                            .launch_convolve_channels_and_derive_token_gates(
                                &arguments.convolution_and_token_gates,
                                convolution_and_token_gates,
                            )
                            .and_then(|()| {
                                kernels.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                                    &arguments.head_normalization_and_chunk_coefficients,
                                    head_normalization_and_chunk_coefficients,
                                )
                            }),
                        DeltaRuleInputGrids::OneNewTokenPerSequence(planned) => kernels
                            .launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                                &arguments, planned,
                            ),
                    }
                }),
            Self::Single { launch, geometry } => launches
                .get(*geometry)
                .copied()
                .ok_or(CudaKernelsError::LaunchGeometryNotInRoundGrids {
                    geometry: *geometry,
                })
                .and_then(|planned| kernels.launch_kernel(&launch.resolve(round_counts), planned)),
        }
    }
}
