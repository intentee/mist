use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;

use crate::constants::LINEAR_ROWS_KIND;
use crate::constants::ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::projection_output_segments::ProjectionOutputSegments;
use crate::router_and_split_output_destination_parameter::RouterAndSplitOutputDestinationParameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouterAndSplitOutputLinearRows {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub router_column_count: NonZeroU32,
    pub router_logits: CudaDeviceRegion,
    pub output_segments: ProjectionOutputSegments,
}

impl RouterAndSplitOutputLinearRows {
    pub(crate) fn destination_parameter(&self) -> RouterAndSplitOutputDestinationParameter {
        RouterAndSplitOutputDestinationParameter {
            router_logits: self.router_logits.device_pointer,
            router_column_count: self.router_column_count.get(),
            split_output_segments: self.output_segments.kernel_parameter(),
        }
    }

    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let total_output_columns = self.total_output_column_count();

        ProjectionLaunchShape::of_output_columns(
            ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
            total_output_columns,
            ProjectionOperandAlignment {
                input_rows: self.input_rows,
                weight: self.weight,
                input_column_count: self.input_column_count,
                output_column_count: total_output_columns,
            }
            .row_tiling(LINEAR_ROWS_KIND),
        )
        .fixed_shape
    }

    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        ProjectionLaunchShape {
            kernels: ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
            fixed_shape,
        }
        .planned_launch(
            self.row_count,
            self.input_column_count,
            self.total_output_column_count(),
        )
    }

    pub(crate) fn total_output_column_count(&self) -> NonZeroU32 {
        self.router_column_count
            .saturating_add(self.output_segments.output_column_count().get())
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            router_column_count,
            router_logits,
            output_segments,
        } = self;

        let weight_required_bytes = router_column_count
            .get()
            .checked_add(output_segments.output_column_count().get())
            .and_then(|total_columns| {
                checked_region_byte_count(
                    &[total_columns, input_column_count.get()],
                    size_of::<u16>(),
                )
            });

        ProjectionGrid {
            kernel: ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR
                .kernel_with_most_output_column_blocks(),
            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
        .and_then(|()| {
            ProjectionLaunchShape {
                kernels: ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
                fixed_shape,
            }
            .ensure_staging()
        })
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument:
                        DenseProjectionBufferArgument::RouterAndSplitOutputLinearRowsInputRows,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), input_column_count.get()],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::RouterAndSplitOutputLinearRowsWeight,
                    allocation: weight,
                    required_byte_count: weight_required_bytes,
                },
                BufferArgumentRequiredBytes {
                    argument:
                        DenseProjectionBufferArgument::RouterAndSplitOutputLinearRowsRouterLogits,
                    allocation: router_logits,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), router_column_count.get()],
                        size_of::<f32>(),
                    ),
                },
            ]
            .into_iter()
            .chain(output_segments.segments().iter().map(
                |&ProjectionOutputSegment {
                     output_column_count,
                     output_rows,
                 }| BufferArgumentRequiredBytes {
                    argument:
                        DenseProjectionBufferArgument::RouterAndSplitOutputLinearRowsOutputSegmentRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), output_column_count.get()],
                        size_of::<u16>(),
                    ),
                },
            ))
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
        })
    }
}
