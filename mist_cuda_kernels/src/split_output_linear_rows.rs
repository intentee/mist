use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;

use crate::constants::BF16_ELEMENT_BYTES;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::projection_output_segments::ProjectionOutputSegments;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitOutputLinearRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_segments: ProjectionOutputSegments,
}

impl<TCount: CountExpression> SplitOutputLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SplitOutputLinearRows {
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
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let output_column_count = self.output_segments.output_column_count();

        ProjectionLaunchShape::of_output_columns(
            SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS,
            output_column_count,
            ProjectionOperandAlignment {
                input_rows: self.input_rows,
                weight: self.weight,
                input_column_count: self.input_column_count,
                output_column_count,
            }
            .row_tiling(LINEAR_ROWS_KERNEL),
        )
        .fixed_shape
    }
}

impl SplitOutputLinearRows {
    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<CudaKernel> {
        ProjectionLaunchShape {
            kernels: SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS,
            fixed_shape,
        }
        .planned_launch(
            self.row_count,
            self.input_column_count,
            self.output_segments.output_column_count(),
        )
    }

    pub(crate) fn tensor_maps_if_wide_enough_for_large_calls(
        &self,
        found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        ) -> Result<CudaTensorMap, CudaKernelsError>,
    ) -> Result<Option<RowGridOperandTensorMaps>, CudaKernelsError> {
        SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS
            .large_call_row_grid_tiles_for(self.input_column_count)
            .map(|_| {
                self.input_column_count
                    .checked_mul(BF16_ELEMENT_BYTES)
                    .ok_or(CudaKernelsError::SplitOutputLinearRowsRowBytesExceedU32 {
                        input_column_count: self.input_column_count,
                    })
                    .and_then(|row_bytes| {
                        RowGridOperandTensorMaps::of_operand_rows(
                            self.input_rows,
                            self.weight,
                            row_bytes,
                            found_or_encoded_tensor_map,
                        )
                    })
            })
            .transpose()
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        } = self;

        let output_column_count = output_segments.output_column_count();

        ProjectionGrid {
            kernel: SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS.kernel_with_most_output_column_blocks(),

            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(CudaKernelsError::ProjectionLaunchOutsideTileShapes)
        .and_then(|()| {
            ProjectionLaunchShape {
                kernels: SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS,
                fixed_shape,
            }
            .ensure_staging()
        })
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: KernelBufferArgument::SplitOutputLinearRowsInputRows,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), input_column_count.get()],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: KernelBufferArgument::SplitOutputLinearRowsWeight,
                    allocation: weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count.get(), input_column_count.get()],
                        size_of::<u16>(),
                    ),
                },
            ]
            .into_iter()
            .chain(output_segments.segments().iter().map(
                |&ProjectionOutputSegment {
                     output_column_count,
                     output_rows,
                 }| BufferArgumentRequiredBytes {
                    argument: KernelBufferArgument::SplitOutputLinearRowsOutputSegmentRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), output_column_count.get()],
                        size_of::<u16>(),
                    ),
                },
            ))
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(CudaKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for SplitOutputLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_segments: self.output_segments.without_buffers(),
            ..self
        }
    }
}
