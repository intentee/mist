use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

use crate::constants::FP8_E4M3_LINEAR_ROWS_KIND;
use crate::constants::FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR;
use crate::constants::FP8_E4M3_SPLIT_OUTPUT_LINEAR_ROWS_BUFFER_NAMES;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::fp8_e4m3_split_output_buffer_names::Fp8E4m3SplitOutputBufferNames;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::projection_output_segments::ProjectionOutputSegments;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8E4m3SplitOutputLinearRows<TCount = NonZeroU32> {
    pub input_rows: Fp8E4m3ActivationRowsAndRowScales,
    pub weight: Fp8E4m3Weight,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_segments: ProjectionOutputSegments,
}

impl<TCount: CountExpression> Fp8E4m3SplitOutputLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> Fp8E4m3SplitOutputLinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        } = self;

        Fp8E4m3SplitOutputLinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_segments,
        }
    }
}

impl<TCount> Fp8E4m3SplitOutputLinearRows<TCount> {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let output_column_count = self.output_segments.output_column_count();

        ProjectionLaunchShape::of_output_columns(
            FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
            output_column_count,
            ProjectionOperandAlignment {
                input_rows: self.input_rows.code_rows,
                weight: self.weight.code_rows,
                input_column_count: self.input_column_count,
                output_column_count,
            }
            .row_tiling(FP8_E4M3_LINEAR_ROWS_KIND),
        )
        .fixed_shape
    }
}

impl Fp8E4m3SplitOutputLinearRows {
    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        ProjectionLaunchShape {
            kernels: FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
            fixed_shape,
        }
        .planned_launch(
            self.row_count,
            self.input_column_count,
            self.output_segments.output_column_count(),
        )
    }

    pub(crate) fn tensor_maps(
        &self,
        found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        )
            -> Result<CudaTensorMap, DenseProjectionKernelsError>,
    ) -> Result<RowGridOperandTensorMaps, DenseProjectionKernelsError> {
        RowGridOperandTensorMaps::of_operand_rows(
            self.input_rows.code_rows,
            self.weight.code_rows,
            self.input_column_count,
            found_or_encoded_tensor_map,
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        ProjectionGrid {
            kernel: FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR
                .kernel_with_most_output_column_blocks(),
            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
        .and_then(|()| {
            ProjectionLaunchShape {
                kernels: FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR,
                fixed_shape,
            }
            .ensure_staging()
        })
        .and_then(|()| {
            self.validate_buffers_reported_as(FP8_E4M3_SPLIT_OUTPUT_LINEAR_ROWS_BUFFER_NAMES)
        })
    }
    pub(crate) fn validate_buffers_reported_as(
        &self,
        Fp8E4m3SplitOutputBufferNames {
            input_code_rows: input_code_rows_argument,
            token_scales: token_scales_argument,
            weight_code_rows: weight_code_rows_argument,
            output_channel_scales: output_channel_scales_argument,
            output_segment_rows: output_segment_rows_argument,
        }: Fp8E4m3SplitOutputBufferNames,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self {
            input_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows: input_code_rows,
                    row_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_segments,
        } = self;
        let output_column_count = output_segments.output_column_count();

        [
            BufferArgumentRequiredBytes {
                argument: input_code_rows_argument,
                allocation: input_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), input_column_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: token_scales_argument,
                allocation: row_scales,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get()],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: weight_code_rows_argument,
                allocation: weight_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count.get(), input_column_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: output_channel_scales_argument,
                allocation: output_channel_scales,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count.get()],
                    size_of::<f32>(),
                ),
            },
        ]
        .into_iter()
        .chain(output_segments.segments().iter().map(
            |&ProjectionOutputSegment {
                 output_column_count: segment_column_count,
                 output_rows,
             }| BufferArgumentRequiredBytes {
                argument: output_segment_rows_argument,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), segment_column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ))
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for Fp8E4m3SplitOutputLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_segments: self.output_segments.without_buffers(),
            ..self
        }
    }
}
