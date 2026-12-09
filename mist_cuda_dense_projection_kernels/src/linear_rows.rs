use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;

use crate::constants::BF16_ELEMENT_BYTES;
use crate::constants::F32_AFFINE_ROWS_KIND;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KIND;
use crate::constants::LINEAR_ROWS_KIND;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::dense_projection_kind::DenseProjectionKind;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::projection_operand_alignment::ProjectionOperandAlignment;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub row_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> LinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> LinearRows {
        let Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        LinearRows {
            input_rows,
            weight,
            row_count: row_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl LinearRows {
    pub(crate) fn fixed_launch_shape(
        &self,
        projection_kind: DenseProjectionKind,
    ) -> FixedLaunchShape {
        ProjectionLaunchShape::of_output_columns(
            projection_kind.kernels,
            self.output_column_count,
            self.row_tiling(projection_kind),
        )
        .fixed_shape
    }

    pub(crate) const fn planned_launch(
        &self,
        DenseProjectionKind { kernels, .. }: DenseProjectionKind,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        ProjectionLaunchShape {
            kernels,
            fixed_shape,
        }
        .planned_launch(
            self.row_count,
            self.input_column_count,
            self.output_column_count,
        )
    }

    pub(crate) fn row_tiling(&self, projection_kind: DenseProjectionKind) -> RowTiling {
        ProjectionOperandAlignment {
            input_rows: self.input_rows,
            weight: self.weight,
            input_column_count: self.input_column_count,
            output_column_count: self.output_column_count,
        }
        .row_tiling(projection_kind)
    }

    pub(crate) fn tensor_maps_if_wide_enough_for_large_calls(
        &self,
        found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        )
            -> Result<CudaTensorMap, DenseProjectionKernelsError>,
    ) -> Result<Option<RowGridOperandTensorMaps>, DenseProjectionKernelsError> {
        LINEAR_ROWS_KIND
            .kernels
            .large_call_row_grid_tiles_for(self.input_column_count)
            .map(|_| {
                self.input_column_count
                    .checked_mul(BF16_ELEMENT_BYTES)
                    .ok_or(DenseProjectionKernelsError::LinearRowsRowBytesExceedU32 {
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

    pub(crate) fn validate_affine_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_projection(F32_AFFINE_ROWS_KIND, fixed_shape)
    }

    pub(crate) fn validate_f32_weight_logit_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_projection(F32_WEIGHT_LOGIT_ROWS_KIND, fixed_shape)
    }

    pub(crate) fn validate_linear_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_projection(LINEAR_ROWS_KIND, fixed_shape)
    }

    pub(crate) fn validate_projection(
        &self,
        DenseProjectionKind {
            kernels,
            input_element_bytes,
            weight_element_bytes,
            output_element_bytes,
            input_rows_argument,
            weight_argument,
            output_rows_argument,
            ..
        }: DenseProjectionKind,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;
        let [row_count, input_column_count, output_column_count] = [
            row_count.get(),
            input_column_count.get(),
            output_column_count.get(),
        ];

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
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, input_column_count],
                        input_element_bytes,
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: weight_argument,
                    allocation: weight,
                    required_byte_count: checked_region_byte_count(
                        &[output_column_count, input_column_count],
                        weight_element_bytes,
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: output_rows_argument,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count, output_column_count],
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

impl<TCount> WithoutBuffers for LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
