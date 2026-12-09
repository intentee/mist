use std::num::NonZeroU32;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_logit_argmax_kernels::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;

use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::VOCABULARY_LOGIT_ROWS_KERNEL;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::linear_rows::LinearRows;
use crate::logit_projection_weight_dtype::LogitProjectionWeightDtype;
use crate::projection_kernel::ProjectionKernel;
use crate::projection_launch_shape::ProjectionLaunchShape;

#[derive(Clone, Copy, Debug)]
pub struct ChunkedLogitProjection {
    projection: LinearRows,
    weight_dtype: LogitProjectionWeightDtype,
    input_row_byte_count: usize,
    fixed_shape: FixedLaunchShape,
    highest_logit_rows: HighestVocabularyLogitRows,
    logit_row_byte_count: usize,
}

impl ChunkedLogitProjection {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a projection whose rows, weight or logits cannot hold a chunk of its row count, of vocabulary token bits or highest logits that cannot hold a chunk's highest logits, or of an input width that does not fit usize.
    pub fn new(
        projection: LinearRows,
        weight_dtype: LogitProjectionWeightDtype,
        vocabulary_token_bits: CudaDeviceRegion,
        highest_logits: CudaDeviceRegion,
    ) -> Result<Self, CudaKernelsError> {
        let projection_kernel = Self::projection_kernel_of(weight_dtype);
        let fixed_shape = projection.fixed_launch_shape(projection_kernel);

        let highest_logit_rows = HighestVocabularyLogitRows {
            logit_rows: projection.output_rows,
            vocabulary_token_bits,
            row_count: projection.row_count,
            logit_row_width: projection.output_column_count,
            highest_logits,
        };
        projection
            .validate_projection(projection_kernel, fixed_shape)
            .and_then(|()| {
                highest_logit_rows
                    .validate()
                    .map_err(CudaKernelsError::HighestLogitRowsRejected)
            })
            .and_then(|()| {
                usize::try_from(projection.input_column_count.get())
                    .map_err(CudaKernelsError::LogitInputColumnCountExceedsUsize)
            })
            .and_then(|input_column_count| {
                usize::try_from(projection.output_column_count.get())
                    .map_err(CudaKernelsError::LogitRowWidthExceedsUsize)
                    .map(|logit_row_width| Self {
                        projection,
                        weight_dtype,
                        input_row_byte_count: input_column_count.saturating_mul(size_of::<u16>()),
                        fixed_shape,
                        highest_logit_rows,
                        logit_row_byte_count: logit_row_width.saturating_mul(size_of::<f32>()),
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of rows past the chunk's capacity or outside its logits, of a context that cannot be made current, or of a kernel that cannot be launched. The launch is only queued: [`CudaKernels::await_queued_kernels`] waits for it.
    pub fn find_highest_vocabulary_logits(
        &self,
        kernels: &CudaKernels,
        first_chunk_row: usize,
        row_count: NonZeroU32,
    ) -> Result<(), CudaKernelsError> {
        let chunk_row_capacity = self.projection.row_count;

        usize::try_from(row_count.get())
            .map_err(CudaKernelsError::HighestLogitRowCountExceedsUsize)
            .and_then(|highest_row_count| {
                usize::try_from(chunk_row_capacity.get())
                    .map_err(CudaKernelsError::LogitChunkRowCapacityExceedsUsize)
                    .and_then(|capacity| {
                        (first_chunk_row.saturating_add(highest_row_count) <= capacity)
                            .then_some(highest_row_count)
                            .ok_or(CudaKernelsError::HighestLogitRowsExceedChunkCapacity {
                                first_chunk_row,
                                row_count,
                                chunk_row_capacity,
                            })
                    })
            })
            .and_then(|highest_row_count| {
                self.highest_logit_rows
                    .logit_rows
                    .sub_region(
                        first_chunk_row.saturating_mul(self.logit_row_byte_count),
                        highest_row_count.saturating_mul(self.logit_row_byte_count),
                    )
                    .and_then(|logit_rows| {
                        let highest_row_byte_count = HighestVocabularyLogitRow::row_byte_count();

                        self.highest_logit_rows
                            .highest_logits
                            .sub_region(
                                first_chunk_row.saturating_mul(highest_row_byte_count),
                                highest_row_count.saturating_mul(highest_row_byte_count),
                            )
                            .map(|highest_logits| HighestVocabularyLogitRows {
                                logit_rows,
                                row_count,
                                highest_logits,
                                ..self.highest_logit_rows
                            })
                    })
                    .map_err(CudaKernelsError::HighestLogitRowsOutsideLogitChunk)
            })
            .and_then(|highest_rows| {
                let logit_argmax = kernels.logit_argmax();

                logit_argmax
                    .launch(
                        kernels.device(),
                        highest_rows,
                        logit_argmax.planned_launch(&highest_rows),
                    )
                    .map_err(CudaKernelsError::LogitArgmaxKernelNotLaunched)
            })
    }

    #[must_use]
    pub const fn highest_logits_region(&self) -> CudaDeviceRegion {
        self.highest_logit_rows.highest_logits
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a chunk with more rows than the logits hold or with rows outside the input rows, of a context that cannot be made current, or of a kernel that cannot be launched. The launch is only queued: [`CudaKernels::await_queued_kernels`] waits for it.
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

                let planned = ProjectionLaunchShape {
                    kernels: Self::projection_kernel_of(self.weight_dtype).kernels,
                    fixed_shape: self.fixed_shape,
                }
                .planned_launch(
                    row_count,
                    self.projection.input_column_count,
                    self.projection.output_column_count,
                );

                kernels.launch_projection(chunk, planned)
            })
    }

    #[must_use]
    pub const fn logit_chunk_region(&self) -> CudaDeviceRegion {
        self.projection.output_rows
    }

    const fn projection_kernel_of(weight_dtype: LogitProjectionWeightDtype) -> ProjectionKernel {
        match weight_dtype {
            LogitProjectionWeightDtype::Bf16 => VOCABULARY_LOGIT_ROWS_KERNEL,
            LogitProjectionWeightDtype::F32 => F32_WEIGHT_LOGIT_ROWS_KERNEL,
        }
    }
}
