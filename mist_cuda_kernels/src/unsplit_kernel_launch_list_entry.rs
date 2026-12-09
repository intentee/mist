use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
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
            single_launches, ..
        }: &RoundPlannedLaunches,
    ) -> Result<(), CudaKernelsError> {
        match self {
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
            } => Self::planned_launch_of_geometry(single_launches, *geometry_index)
                .and_then(|planned| kernels.launch_kernel(&launch.resolve(round_counts), planned)),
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
