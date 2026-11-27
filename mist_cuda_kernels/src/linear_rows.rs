use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::F32_AFFINE_ROWS_KERNEL;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::LOGIT_ROWS_KERNEL;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::launch_shape::LaunchShape;
use crate::projection_kernel::ProjectionKernel;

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
    pub(crate) fn ensure_projection_grid(
        &self,
        kernel: CudaKernel,
    ) -> Result<(), CudaKernelsError> {
        let output_column_block_count =
            self.output_column_count
                .get()
                .div_ceil(LaunchShape::output_columns_per_block(
                    self.output_column_count,
                ));

        (output_column_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                CudaKernelsError::ProjectionOutputColumnBlocksPastGridLimit {
                    kernel,
                    output_column_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
    }

    pub(crate) fn validate_affine_rows(&self) -> Result<(), CudaKernelsError> {
        self.validate_projection(F32_AFFINE_ROWS_KERNEL)
    }

    pub(crate) fn validate_f32_weight_logit_rows(&self) -> Result<(), CudaKernelsError> {
        self.validate_projection(F32_WEIGHT_LOGIT_ROWS_KERNEL)
    }

    pub(crate) fn validate_linear_rows(&self) -> Result<(), CudaKernelsError> {
        self.validate_projection(LINEAR_ROWS_KERNEL)
    }

    pub(crate) fn validate_logit_rows(&self) -> Result<(), CudaKernelsError> {
        self.validate_projection(LOGIT_ROWS_KERNEL)
    }

    fn validate_projection(
        &self,
        ProjectionKernel {
            kernel,
            input_element_bytes,
            weight_element_bytes,
            output_element_bytes,
            input_rows_argument,
            weight_argument,
            output_rows_argument,
        }: ProjectionKernel,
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

        self.ensure_projection_grid(kernel).and_then(|()| {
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
