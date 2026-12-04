use crate::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use crate::cholesky_block::CholeskyBlock;
use crate::constants::OFFLINE_QUANTIZATION_KERNEL_SHAPES;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::round_doubles_to_floats::RoundDoublesToFloats;
use crate::row_tiling::RowTiling;
use crate::sweep_gptq_column_block::SweepGptqColumnBlock;

#[derive(Clone, Copy, Debug)]
pub enum GptqKernelLaunch {
    AccumulateGptqBlockErrorsIntoPendingUpdates(AccumulateGptqBlockErrorsIntoPendingUpdates),
    FactorCholeskyDiagonalBlock(FactorCholeskyDiagonalBlock),
    RoundDoublesToFloats(RoundDoublesToFloats),
    SolveCholeskyPanel(CholeskyBlock),
    SweepGptqColumnBlock(SweepGptqColumnBlock),
    UpdateCholeskyTrailingRows(CholeskyBlock),
}

impl GptqKernelLaunch {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let threads_per_block = match self {
            Self::RoundDoublesToFloats(_) => return FixedLaunchShape::elementwise(),
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates(_) => {
                OFFLINE_QUANTIZATION_KERNEL_SHAPES.gptq_pending_update_threads_per_block
            }
            Self::FactorCholeskyDiagonalBlock(_) => {
                OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_block_columns
            }
            Self::SolveCholeskyPanel(_) => {
                OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_panel_threads_per_block
            }
            Self::SweepGptqColumnBlock(_) => {
                OFFLINE_QUANTIZATION_KERNEL_SHAPES.gptq_sweep_threads_per_block
            }
            Self::UpdateCholeskyTrailingRows(_) => {
                OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_trailing_threads_per_block
            }
        };

        FixedLaunchShape {
            block_count_y: 1,
            threads_per_block,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        match self {
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates(arguments) => fixed_shape
                .planned_launch(
                    CudaKernel::AccumulateGptqBlockErrorsIntoPendingUpdates,
                    arguments.tile_count(),
                ),
            Self::FactorCholeskyDiagonalBlock(_) => {
                fixed_shape.planned_launch(CudaKernel::FactorCholeskyDiagonalBlock, 1)
            }
            Self::RoundDoublesToFloats(RoundDoublesToFloats { element_count, .. }) => fixed_shape
                .planned_elementwise_launch(CudaKernel::RoundDoublesToFloats, *element_count),
            Self::SolveCholeskyPanel(block) => fixed_shape.planned_launch(
                CudaKernel::SolveCholeskyPanel,
                block
                    .trailing_column_count()
                    .div_ceil(OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_panel_threads_per_block),
            ),
            Self::SweepGptqColumnBlock(arguments) => fixed_shape.planned_launch(
                arguments.kernel(),
                arguments
                    .row_count
                    .get()
                    .div_ceil(OFFLINE_QUANTIZATION_KERNEL_SHAPES.gptq_sweep_threads_per_block),
            ),
            Self::UpdateCholeskyTrailingRows(block) => {
                let tiles_per_side = block
                    .trailing_column_count()
                    .div_ceil(OFFLINE_QUANTIZATION_KERNEL_SHAPES.cholesky_trailing_tile_columns);

                fixed_shape.planned_launch(
                    CudaKernel::UpdateCholeskyTrailingRows,
                    tiles_per_side.saturating_mul(tiles_per_side),
                )
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        match self {
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates(arguments) => arguments.validate(),
            Self::FactorCholeskyDiagonalBlock(arguments) => arguments.validate(),
            Self::RoundDoublesToFloats(arguments) => arguments.validate(),
            Self::SolveCholeskyPanel(block) | Self::UpdateCholeskyTrailingRows(block) => {
                block.validate_with_trailing_columns()
            }
            Self::SweepGptqColumnBlock(arguments) => arguments.validate(),
        }
    }
}
