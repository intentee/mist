use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::F32_AFFINE_ROWS_KERNEL;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::PROJECTION_TILE;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::projection_kernel::ProjectionKernel;
use crate::row_tiling::RowTiling;

#[derive(Clone, Copy, Debug)]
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
    pub fn resolve(self, counts: TCount::Counts) -> LinearRows {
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
    pub(crate) const fn planned_launch(
        &self,
        ProjectionKernel {
            rows_kernel,
            row_tiles_kernel,
            ..
        }: ProjectionKernel,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        fixed_shape.planned_projection_launch(self.row_count, rows_kernel, row_tiles_kernel)
    }

    pub(crate) fn row_tiling(
        &self,
        ProjectionKernel {
            input_element_bytes,
            weight_element_bytes,
            ..
        }: ProjectionKernel,
    ) -> RowTiling {
        if PROJECTION_TILE.admits_vector_loads(
            self.input_rows,
            self.input_column_count,
            input_element_bytes,
        ) && PROJECTION_TILE.admits_vector_loads(
            self.weight,
            self.input_column_count,
            weight_element_bytes,
        ) {
            RowTiling::Available {
                column_block_count: self
                    .output_column_count
                    .get()
                    .div_ceil(PROJECTION_TILE.columns()),
            }
        } else {
            RowTiling::Unavailable
        }
    }

    pub(crate) fn validate_affine_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
        self.validate_projection(F32_AFFINE_ROWS_KERNEL, fixed_shape)
    }

    pub(crate) fn validate_f32_weight_logit_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
        self.validate_projection(F32_WEIGHT_LOGIT_ROWS_KERNEL, fixed_shape)
    }

    pub(crate) fn validate_linear_rows(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
        self.validate_projection(LINEAR_ROWS_KERNEL, fixed_shape)
    }

    pub(crate) fn validate_projection(
        &self,
        ProjectionKernel {
            rows_kernel,
            input_element_bytes,
            weight_element_bytes,
            output_element_bytes,
            input_rows_argument,
            weight_argument,
            output_rows_argument,
            ..
        }: ProjectionKernel,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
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

        fixed_shape
            .ensure_projection_grid(rows_kernel)
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: input_rows_argument,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, input_column_count],
                            input_element_bytes,
                        ),
                    },
                    BufferRequirement {
                        argument: weight_argument,
                        allocation: weight,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count, input_column_count],
                            weight_element_bytes,
                        ),
                    },
                    BufferRequirement {
                        argument: output_rows_argument,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, output_column_count],
                            output_element_bytes,
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
