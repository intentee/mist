use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::linear_rows::LinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::round_planned_launches::RoundPlannedLaunches;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::unsplit_kernel_launch::UnsplitKernelLaunch;

#[derive(Clone, Debug)]
pub enum UnsplitKernelLaunchListEntry<TCountExpression: CountExpression> {
    DeltaRuleInputs {
        arguments: Box<DeriveDeltaRuleInputs<TCountExpression>>,
        geometry_index: usize,
    },
    Fp8E4m3LinearRows {
        arguments: Box<Fp8E4m3LinearRows<TCountExpression>>,
        tensor_maps: Box<RowGridOperandTensorMaps>,
        geometry_index: usize,
    },
    Fp8E4m3SplitOutputLinearRows {
        arguments: Box<Fp8E4m3SplitOutputLinearRows<TCountExpression>>,
        tensor_maps: Box<RowGridOperandTensorMaps>,
        geometry_index: usize,
    },
    LinearRows {
        arguments: Box<LinearRows<TCountExpression>>,
        tensor_maps: Option<Box<RowGridOperandTensorMaps>>,
        geometry_index: usize,
    },
    Nvfp4LinearRows {
        arguments: Box<Nvfp4LinearRows<TCountExpression>>,
        tensor_maps: Option<Box<Nvfp4LinearTensorMaps>>,
        geometry_index: usize,
    },
    PairedFp8E4m3AndBf16Projections {
        arguments: Box<PairedFp8E4m3AndBf16Projections<TCountExpression>>,
        tensor_maps: Box<PairedProjectionTensorMaps>,
        geometry_index: usize,
    },
    Single {
        launch: Box<UnsplitKernelLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    SplitOutputLinearRows {
        arguments: Box<SplitOutputLinearRows<TCountExpression>>,
        tensor_maps: Option<Box<RowGridOperandTensorMaps>>,
        geometry_index: usize,
    },
}

impl<TCountExpression: CountExpression> UnsplitKernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        round_counts: &TCountExpression::RoundCounts,
        RoundPlannedLaunches {
            delta_rule_inputs,
            single_launches,
            ..
        }: &RoundPlannedLaunches,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::DeltaRuleInputs {
                arguments,
                geometry_index,
            } => Self::enqueue_delta_rule_inputs(
                kernels,
                &arguments.resolve(round_counts),
                delta_rule_inputs,
                *geometry_index,
            ),
            Self::Fp8E4m3LinearRows {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_fp8_e4m3_linear_rows(
                        arguments.resolve(round_counts),
                        tensor_maps,
                        planned,
                    )
                },
            ),
            Self::Fp8E4m3SplitOutputLinearRows {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_fp8_e4m3_split_output_linear_rows(
                        arguments.resolve(round_counts),
                        tensor_maps,
                        planned,
                    )
                },
            ),
            Self::LinearRows {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_linear_rows(
                        arguments.resolve(round_counts),
                        tensor_maps.as_deref(),
                        planned,
                    )
                },
            ),
            Self::Nvfp4LinearRows {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_nvfp4_linear_rows(
                        arguments.resolve(round_counts),
                        tensor_maps.as_deref(),
                        planned,
                    )
                },
            ),
            Self::PairedFp8E4m3AndBf16Projections {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_paired_fp8_e4m3_and_bf16_projections(
                        arguments.resolve(round_counts),
                        tensor_maps,
                        planned,
                    )
                },
            ),
            Self::Single {
                launch,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_kernel(&launch.resolve(round_counts), planned, dependent_launch)
                },
            ),
            Self::SplitOutputLinearRows {
                arguments,
                tensor_maps,
                geometry_index,
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index).and_then(
                |planned| {
                    kernels.launch_split_output_linear_rows(
                        arguments.resolve(round_counts),
                        tensor_maps.as_deref(),
                        planned,
                    )
                },
            ),
        }
    }

    fn enqueue_delta_rule_inputs(
        kernels: &CudaKernels,
        arguments: &DeriveDeltaRuleInputs,
        delta_rule_input_planned_launches: &[DeltaRuleInputPlannedLaunches],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        delta_rule_input_planned_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::DeltaRuleInputGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned_launches| match planned_launches {
                DeltaRuleInputPlannedLaunches::ConvolutionThenChunkCoefficients {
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
                DeltaRuleInputPlannedLaunches::OneNewTokenPerSequence(planned) => kernels
                    .launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                        arguments, planned,
                    ),
            })
    }

    fn planned_launch_of_geometry(
        single_launches: &[PlannedKernelLaunch<CudaKernel>],
        geometry_index: usize,
    ) -> Result<PlannedKernelLaunch<CudaKernel>, CudaKernelsError> {
        single_launches
            .get(geometry_index)
            .copied()
            .ok_or(CudaKernelsError::LaunchGeometryNotInRoundPlannedLaunches { geometry_index })
    }
}
