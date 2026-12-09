use std::num::NonZeroU32;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::logit_projection_weight_dtype::LogitProjectionWeightDtype;
use mist_cuda_dense_projection_kernels::vocabulary_logit_projection::VocabularyLogitProjection;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_logit_argmax_kernels::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;

use crate::whole_vocabulary_argmax_per_token_chunk_error::WholeVocabularyArgmaxPerTokenChunkError;

#[derive(Clone, Copy, Debug)]
pub struct WholeVocabularyArgmaxPerTokenChunk {
    projection: VocabularyLogitProjection,
    input_row_byte_count: usize,
    fixed_shape: FixedLaunchShape,
    highest_logit_rows: HighestVocabularyLogitRows,
    logit_row_byte_count: usize,
}

impl WholeVocabularyArgmaxPerTokenChunk {
    /// # Errors
    ///
    /// Returns the [`WholeVocabularyArgmaxPerTokenChunkError`] of a projection whose rows, weight or logits cannot hold a chunk of its row count, of vocabulary token bits or highest logits that cannot hold a chunk's highest logits, or of an input width that does not fit usize.
    pub fn new(
        projection: LinearRows,
        weight_dtype: LogitProjectionWeightDtype,
        vocabulary_token_bits: CudaDeviceRegion,
        highest_logits: CudaDeviceRegion,
    ) -> Result<Self, WholeVocabularyArgmaxPerTokenChunkError> {
        let vocabulary_logit_projection = VocabularyLogitProjection {
            rows: projection,
            weight_dtype,
        };
        let fixed_shape = vocabulary_logit_projection.fixed_launch_shape();

        let highest_logit_rows = HighestVocabularyLogitRows {
            logit_rows: projection.output_rows,
            vocabulary_token_bits,
            row_count: projection.row_count,
            logit_row_width: projection.output_column_count,
            highest_logits,
        };
        vocabulary_logit_projection
            .validate(fixed_shape)
            .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitProjectionRejected)
            .and_then(|()| {
                highest_logit_rows
                    .validate()
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::HighestLogitRowsRejected)
            })
            .and_then(|()| {
                usize::try_from(projection.input_column_count.get()).map_err(
                    WholeVocabularyArgmaxPerTokenChunkError::LogitInputColumnCountExceedsUsize,
                )
            })
            .and_then(|input_column_count| {
                usize::try_from(projection.output_column_count.get())
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitRowWidthExceedsUsize)
                    .map(|logit_row_width| Self {
                        projection: vocabulary_logit_projection,
                        input_row_byte_count: input_column_count.saturating_mul(size_of::<u16>()),
                        fixed_shape,
                        highest_logit_rows,
                        logit_row_byte_count: logit_row_width.saturating_mul(size_of::<f32>()),
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`WholeVocabularyArgmaxPerTokenChunkError`] of rows past the chunk's capacity or outside its logits, of a context that cannot be made current, or of a kernel that cannot be launched. The launch is only queued: [`KernelFamilies::await_queued_kernels`] waits for it.
    pub fn find_highest_vocabulary_logits(
        &self,
        kernels: &KernelFamilies,
        first_chunk_row: usize,
        row_count: NonZeroU32,
    ) -> Result<(), WholeVocabularyArgmaxPerTokenChunkError> {
        let chunk_row_capacity = self.projection.rows.row_count;

        usize::try_from(row_count.get())
            .map_err(WholeVocabularyArgmaxPerTokenChunkError::HighestLogitRowCountExceedsUsize)
            .and_then(|highest_row_count| {
                usize::try_from(chunk_row_capacity.get())
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitChunkRowCapacityExceedsUsize)
                    .and_then(|capacity| {
                        (first_chunk_row.saturating_add(highest_row_count) <= capacity)
                            .then_some(highest_row_count)
                            .ok_or(WholeVocabularyArgmaxPerTokenChunkError::HighestLogitRowsExceedChunkCapacity {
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
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::HighestLogitRowsOutsideLogitChunk)
            })
            .and_then(|highest_rows| {
                let logit_argmax = kernels.logit_argmax();

                logit_argmax
                    .launch(
                        kernels.device(),
                        highest_rows,
                        logit_argmax.planned_launch(&highest_rows),
                    )
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitArgmaxKernelNotLaunched)
            })
    }

    #[must_use]
    pub const fn highest_logits_region(&self) -> CudaDeviceRegion {
        self.highest_logit_rows.highest_logits
    }

    /// # Errors
    ///
    /// Returns the [`WholeVocabularyArgmaxPerTokenChunkError`] of a chunk with more rows than the logits hold or with rows outside the input rows, of a context that cannot be made current, or of a kernel that cannot be launched. The launch is only queued: [`KernelFamilies::await_queued_kernels`] waits for it.
    pub fn launch_chunk(
        &self,
        kernels: &KernelFamilies,
        first_input_row: usize,
        row_count: NonZeroU32,
    ) -> Result<(), WholeVocabularyArgmaxPerTokenChunkError> {
        let LinearRows {
            input_rows,
            row_count: chunk_row_capacity,
            ..
        } = self.projection.rows;

        (row_count <= chunk_row_capacity)
            .then_some(())
            .ok_or(
                WholeVocabularyArgmaxPerTokenChunkError::LogitChunkRowsExceedChunkCapacity {
                    row_count,
                    chunk_row_capacity,
                },
            )
            .and_then(|()| {
                usize::try_from(row_count.get()).map_err(
                    WholeVocabularyArgmaxPerTokenChunkError::LogitChunkRowCountExceedsUsize,
                )
            })
            .and_then(|chunk_rows| {
                input_rows
                    .sub_region(
                        first_input_row.saturating_mul(self.input_row_byte_count),
                        chunk_rows.saturating_mul(self.input_row_byte_count),
                    )
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitChunkOutsideInputRows)
            })
            .and_then(|chunk_input_rows| {
                let chunk = LinearRows {
                    input_rows: chunk_input_rows,
                    row_count,
                    ..self.projection.rows
                };
                let chunk_projection = VocabularyLogitProjection {
                    rows: chunk,
                    ..self.projection
                };

                kernels
                    .dense_projection()
                    .launch_vocabulary_logit_projection(
                        kernels.device(),
                        &chunk_projection,
                        chunk_projection.planned_launch(self.fixed_shape),
                    )
                    .map_err(WholeVocabularyArgmaxPerTokenChunkError::LogitChunkNotLaunched)
            })
    }

    #[must_use]
    pub const fn logit_chunk_region(&self) -> CudaDeviceRegion {
        self.projection.rows.output_rows
    }
}
