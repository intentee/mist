use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use crate::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use crate::constants::COLUMN_GRAM_KERNEL_SHAPES;
use crate::quantization_calibration_kernel::QuantizationCalibrationKernel;
use crate::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;
use crate::scatter_rows::ScatterRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantizationCalibrationLaunch<TCount = NonZeroU32> {
    AccumulateGram(AccumulateUpperTriangleOfColumnGram<TCount>),
    AccumulateRunningAbsoluteMaximum(AccumulateRunningAbsoluteMaximumOfRows<TCount>),
    Scatter(ScatterRows<TCount>),
}

impl<TCount: CountExpression> QuantizationCalibrationLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> QuantizationCalibrationLaunch {
        match self {
            Self::AccumulateGram(arguments) => {
                QuantizationCalibrationLaunch::AccumulateGram(arguments.resolve(counts))
            }
            Self::AccumulateRunningAbsoluteMaximum(arguments) => {
                QuantizationCalibrationLaunch::AccumulateRunningAbsoluteMaximum(
                    arguments.resolve(counts),
                )
            }
            Self::Scatter(arguments) => {
                QuantizationCalibrationLaunch::Scatter(arguments.resolve(counts))
            }
        }
    }
}

impl QuantizationCalibrationLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::AccumulateGram(_) => FixedLaunchShape {
                block_count_y: 1,
                threads_per_block: COLUMN_GRAM_KERNEL_SHAPES.threads_per_block,
                row_tiling: RowTiling::Unavailable,
            },
            Self::AccumulateRunningAbsoluteMaximum(AccumulateRunningAbsoluteMaximumOfRows {
                column_count,
                ..
            }) => FixedLaunchShape::block_per_row_in_whole_warps(*column_count),
            Self::Scatter(ScatterRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<QuantizationCalibrationKernel> {
        match self {
            Self::AccumulateGram(arguments) => fixed_shape.planned_launch(
                QuantizationCalibrationKernel::AccumulateUpperTriangleOfColumnGram,
                arguments.tile_count(),
            ),
            Self::AccumulateRunningAbsoluteMaximum(AccumulateRunningAbsoluteMaximumOfRows {
                row_count,
                ..
            }) => fixed_shape.planned_launch(
                QuantizationCalibrationKernel::AccumulateRunningAbsoluteMaximumOfRows,
                row_count.get(),
            ),
            Self::Scatter(ScatterRows { row_count, .. }) => fixed_shape
                .planned_launch(QuantizationCalibrationKernel::ScatterRows, row_count.get()),
        }
    }

    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of a Gram matrix not on f64 boundaries, of columns that are not whole Gram tiles, or of buffers too small for the rows.
    pub fn validate(&self) -> Result<(), QuantizationCalibrationKernelsError> {
        match self {
            Self::AccumulateGram(arguments) => arguments.validate(),
            Self::AccumulateRunningAbsoluteMaximum(arguments) => arguments.validate(),
            Self::Scatter(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for QuantizationCalibrationLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AccumulateGram(accumulate_gram) => {
                Self::AccumulateGram(accumulate_gram.without_buffers())
            }
            Self::AccumulateRunningAbsoluteMaximum(accumulate_running_absolute_maximum) => {
                Self::AccumulateRunningAbsoluteMaximum(
                    accumulate_running_absolute_maximum.without_buffers(),
                )
            }
            Self::Scatter(scatter) => Self::Scatter(scatter.without_buffers()),
        }
    }
}
