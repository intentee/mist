use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::linear_rows::LinearRows;
use crate::logit_weight_dtype::LogitWeightDtype;

#[derive(Clone, Copy, Debug)]
pub struct ChunkedLogitProjection {
    projection: LinearRows,
    logit_weight: LogitWeightDtype,
    input_row_byte_count: usize,
}

impl ChunkedLogitProjection {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a projection whose rows, weight or logits cannot hold a chunk of its row count, or whose input width does not fit usize.
    pub fn new(
        projection: LinearRows,
        logit_weight: LogitWeightDtype,
    ) -> Result<Self, CudaKernelsError> {
        match logit_weight {
            LogitWeightDtype::Bf16 => projection.validate_logit_rows(),
            LogitWeightDtype::F32 => projection.validate_f32_weight_logit_rows(),
        }
        .and_then(|()| {
            usize::try_from(projection.input_column_count.get())
                .map_err(CudaKernelsError::LogitInputColumnCountExceedsUsize)
        })
        .map(|input_column_count| Self {
            projection,
            logit_weight,
            input_row_byte_count: input_column_count.saturating_mul(size_of::<u16>()),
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

                match self.logit_weight {
                    LogitWeightDtype::Bf16 => kernels.launch_logit_rows(chunk),
                    LogitWeightDtype::F32 => kernels.launch_f32_weight_logit_rows(chunk),
                }
            })
    }

    #[must_use]
    pub const fn logit_chunk(&self) -> CudaDeviceRegion {
        self.projection.output_rows
    }
}
