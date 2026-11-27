use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::LOGIT_ROWS_KERNEL;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::linear_rows::LinearRows;
use crate::logit_projection_weight_dtype::LogitProjectionWeightDtype;
use crate::projection_kernel::ProjectionKernel;

#[derive(Clone, Copy, Debug)]
pub struct ChunkedLogitProjection {
    projection: LinearRows,
    projection_kernel: ProjectionKernel,
    input_row_byte_count: usize,
    fixed_shape: FixedLaunchShape,
}

impl ChunkedLogitProjection {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a projection whose rows, weight or logits cannot hold a chunk of its row count, or whose input width does not fit usize.
    pub fn new(
        projection: LinearRows,
        weight_dtype: LogitProjectionWeightDtype,
    ) -> Result<Self, CudaKernelsError> {
        let projection_kernel = match weight_dtype {
            LogitProjectionWeightDtype::Bf16 => LOGIT_ROWS_KERNEL,
            LogitProjectionWeightDtype::F32 => F32_WEIGHT_LOGIT_ROWS_KERNEL,
        };
        let fixed_shape = FixedLaunchShape::projection(
            projection.output_column_count,
            projection.row_tiling(projection_kernel),
        );

        projection
            .validate_projection(projection_kernel, fixed_shape)
            .and_then(|()| {
                usize::try_from(projection.input_column_count.get())
                    .map_err(CudaKernelsError::LogitInputColumnCountExceedsUsize)
            })
            .map(|input_column_count| Self {
                projection,
                projection_kernel,
                input_row_byte_count: input_column_count.saturating_mul(size_of::<u16>()),
                fixed_shape,
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a chunk with more rows than the logits hold or with rows outside the input rows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn launch_chunk(
        &self,
        kernels: &CudaKernels,
        first_input_row: usize,
        row_count: NonZeroU32,
    ) -> Result<(), CudaKernelsError> {
        let LinearRows {
            input_rows,
            row_count: chunk_row_capacity,
            ..
        } = self.projection;

        (row_count <= chunk_row_capacity)
            .then_some(())
            .ok_or(CudaKernelsError::LogitChunkRowsExceedChunkCapacity {
                row_count,
                chunk_row_capacity,
            })
            .and_then(|()| {
                usize::try_from(row_count.get())
                    .map_err(CudaKernelsError::LogitChunkRowCountExceedsUsize)
            })
            .and_then(|chunk_rows| {
                input_rows
                    .sub_region(
                        first_input_row.saturating_mul(self.input_row_byte_count),
                        chunk_rows.saturating_mul(self.input_row_byte_count),
                    )
                    .map_err(CudaKernelsError::LogitChunkOutsideInputRows)
            })
            .and_then(|chunk_input_rows| {
                let chunk = LinearRows {
                    input_rows: chunk_input_rows,
                    row_count,
                    ..self.projection
                };

                let planned = self.fixed_shape.planned_projection_launch(
                    row_count,
                    self.projection_kernel.rows_kernel,
                    self.projection_kernel.row_tiles_kernel,
                );

                kernels
                    .launch_projection(chunk, planned)
                    .and_then(|()| kernels.await_kernel(planned.kernel))
            })
    }

    #[must_use]
    pub const fn logit_chunk_region(&self) -> CudaDeviceRegion {
        self.projection.output_rows
    }
}
