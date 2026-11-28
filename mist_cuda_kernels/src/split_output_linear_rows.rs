use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::constants::SPLIT_OUTPUT_SEGMENT_COUNT;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::row_tiling::RowTiling;

#[derive(Clone, Copy, Debug)]
pub struct SplitOutputLinearRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_segments: [ProjectionOutputSegment; SPLIT_OUTPUT_SEGMENT_COUNT],
}

impl<TCount: CountExpression> SplitOutputLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> SplitOutputLinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        } = self;

        SplitOutputLinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_segments,
        }
    }
}

impl<TCount> SplitOutputLinearRows<TCount> {
    #[must_use]
    pub fn output_column_count(&self) -> NonZeroU32 {
        let [first_segment, later_segments @ ..] = &self.output_segments;

        later_segments.iter().fold(
            first_segment.output_column_count,
            |output_column_count,
             &ProjectionOutputSegment {
                 output_column_count: segment_column_count,
                 ..
             }| output_column_count.saturating_add(segment_column_count.get()),
        )
    }

    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let output_column_count = self.output_column_count();

        FixedLaunchShape::projection(
            output_column_count,
            if PROJECTION_TILE.admits_vector_loads(
                self.input_rows,
                self.input_column_count,
                size_of::<u16>(),
            ) && PROJECTION_TILE.admits_vector_loads(
                self.weight,
                self.input_column_count,
                size_of::<u16>(),
            ) {
                RowTiling::Available {
                    column_block_count: output_column_count
                        .get()
                        .div_ceil(PROJECTION_TILE.columns()),
                }
            } else {
                RowTiling::Unavailable
            },
        )
    }
}

impl SplitOutputLinearRows {
    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        fixed_shape.planned_projection_launch(
            self.row_count,
            CudaKernel::SplitOutputLinearRows,
            CudaKernel::SplitOutputLinearRowTiles,
        )
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        } = self;

        let output_column_count = self.output_column_count();

        fixed_shape
            .ensure_projection_grid(CudaKernel::SplitOutputLinearRows)
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::SplitOutputLinearRowsInputRows,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), input_column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::SplitOutputLinearRowsWeight,
                        allocation: weight,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count.get(), input_column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                ]
                .into_iter()
                .chain(output_segments.iter().map(
                    |&ProjectionOutputSegment {
                         output_column_count,
                         output_rows,
                     }| BufferRequirement {
                        argument: KernelBufferArgument::SplitOutputLinearRowsOutputSegmentRows,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), output_column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                ))
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
