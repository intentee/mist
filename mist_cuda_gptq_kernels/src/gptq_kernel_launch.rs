use crate::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use crate::cholesky_block::CholeskyBlock;
use crate::constants::GPTQ_KERNEL_SHAPES;
use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;
use crate::gptq_kernel::GptqKernel;
use crate::gptq_planned_launch::GptqPlannedLaunch;
use crate::round_doubles_to_floats::RoundDoublesToFloats;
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
    pub(crate) const fn planned_launch(&self) -> GptqPlannedLaunch {
        match self {
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates(arguments) => GptqPlannedLaunch {
                kernel: GptqKernel::AccumulateGptqBlockErrorsIntoPendingUpdates,
                block_count: arguments.tile_count(),
                threads_per_block: GPTQ_KERNEL_SHAPES.gptq_pending_update_threads_per_block,
            },
            Self::FactorCholeskyDiagonalBlock(_) => GptqPlannedLaunch {
                kernel: GptqKernel::FactorCholeskyDiagonalBlock,
                block_count: 1,
                threads_per_block: GPTQ_KERNEL_SHAPES.cholesky_block_columns,
            },
            Self::RoundDoublesToFloats(RoundDoublesToFloats { element_count, .. }) => {
                GptqPlannedLaunch {
                    kernel: GptqKernel::RoundDoublesToFloats,
                    block_count: element_count
                        .get()
                        .div_ceil(GPTQ_KERNEL_SHAPES.round_doubles_threads_per_block),
                    threads_per_block: GPTQ_KERNEL_SHAPES.round_doubles_threads_per_block,
                }
            }
            Self::SolveCholeskyPanel(block) => GptqPlannedLaunch {
                kernel: GptqKernel::SolveCholeskyPanel,
                block_count: block
                    .trailing_column_count()
                    .div_ceil(GPTQ_KERNEL_SHAPES.cholesky_panel_threads_per_block),
                threads_per_block: GPTQ_KERNEL_SHAPES.cholesky_panel_threads_per_block,
            },
            Self::SweepGptqColumnBlock(arguments) => GptqPlannedLaunch {
                kernel: arguments.kernel(),
                block_count: arguments
                    .row_count
                    .get()
                    .div_ceil(GPTQ_KERNEL_SHAPES.gptq_sweep_threads_per_block),
                threads_per_block: GPTQ_KERNEL_SHAPES.gptq_sweep_threads_per_block,
            },
            Self::UpdateCholeskyTrailingRows(block) => {
                let tiles_per_side = block
                    .trailing_column_count()
                    .div_ceil(GPTQ_KERNEL_SHAPES.cholesky_trailing_tile_columns);

                GptqPlannedLaunch {
                    kernel: GptqKernel::UpdateCholeskyTrailingRows,
                    block_count: tiles_per_side.saturating_mul(tiles_per_side),
                    threads_per_block: GPTQ_KERNEL_SHAPES.cholesky_trailing_threads_per_block,
                }
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaGptqKernelsError> {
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
