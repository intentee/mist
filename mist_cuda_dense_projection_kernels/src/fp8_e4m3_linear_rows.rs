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
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

use crate::constants::FP8_E4M3_LINEAR_ROWS_KIND;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::dense_projection_kind::DenseProjectionKind;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8E4m3LinearRows<TCount = NonZeroU32> {
    pub input_rows: Fp8E4m3ActivationRowsAndRowScales,
    pub weight: Fp8E4m3Weight,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Fp8E4m3LinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> Fp8E4m3LinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Fp8E4m3LinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl Fp8E4m3LinearRows {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        ProjectionLaunchShape::of_output_columns(
            FP8_E4M3_LINEAR_ROWS_KIND.kernels,
            self.output_column_count,
            ProjectionOperandAlignment {
                input_rows: self.input_rows.code_rows,
                weight: self.weight.code_rows,
                input_column_count: self.input_column_count,
                output_column_count: self.output_column_count,
            }
            .row_tiling(FP8_E4M3_LINEAR_ROWS_KIND),
        )
        .fixed_shape
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        ProjectionLaunchShape {
            kernels: FP8_E4M3_LINEAR_ROWS_KIND.kernels,
            fixed_shape,
        }
        .planned_launch(
            self.row_count,
            self.input_column_count,
            self.output_column_count,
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
            output_column_count,
            output_rows,
        } = self;
        let DenseProjectionKind {
            kernels,
            input_element_bytes,
            weight_element_bytes,
            output_element_bytes,
            input_rows_argument,
            weight_argument,
            output_rows_argument,
        } = FP8_E4M3_LINEAR_ROWS_KIND;

        ProjectionGrid {
            kernel: kernels.kernel_with_most_output_column_blocks(),

            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
        .and_then(|()| {
            ProjectionLaunchShape {
                kernels,
                fixed_shape,
            }
            .ensure_staging()
        })
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: input_rows_argument,
                    allocation: input_code_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), input_column_count.get()],
                        input_element_bytes,
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::Fp8E4m3LinearRowsTokenScales,
                    allocation: row_scales,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get()],
                        size_of::<f32>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: weight_argument,
                    allocation: weight_code_rows,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count.get(), input_column_count.get()],
                        weight_element_bytes,
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::Fp8E4m3LinearRowsOutputChannelScales,
                    allocation: output_channel_scales,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count.get()],
                        size_of::<f32>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: output_rows_argument,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), output_column_count.get()],
                        output_element_bytes,
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for Fp8E4m3LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
