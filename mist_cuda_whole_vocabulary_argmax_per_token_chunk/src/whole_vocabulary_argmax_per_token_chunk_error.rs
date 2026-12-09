use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels_error::LogitArgmaxKernelsError;

#[derive(Debug, Error)]
pub enum WholeVocabularyArgmaxPerTokenChunkError {
    #[error(
        "a logit chunk of {row_count} rows exceeds the {chunk_row_capacity} rows the logits hold"
    )]
    LogitChunkRowsExceedChunkCapacity {
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("the width of a logit row does not fit usize")]
    LogitRowWidthExceedsUsize(#[source] TryFromIntError),
    #[error("the rows a logit chunk holds do not fit usize")]
    LogitChunkRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("a row count of highest logit rows does not fit usize")]
    HighestLogitRowCountExceedsUsize(#[source] TryFromIntError),
    #[error(
        "{row_count} highest logit rows from chunk row {first_chunk_row} exceed the {chunk_row_capacity} rows the logits hold"
    )]
    HighestLogitRowsExceedChunkCapacity {
        first_chunk_row: usize,
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("highest logit rows lie outside the logits of a chunk")]
    HighestLogitRowsOutsideLogitChunk(#[source] CudaDeviceRegionError),
    #[error("the input column count of the logits does not fit usize")]
    LogitInputColumnCountExceedsUsize(#[source] TryFromIntError),
    #[error("the rows of a logit chunk do not fit usize")]
    LogitChunkRowCountExceedsUsize(#[source] TryFromIntError),
    #[error("the vocabulary logit projection cannot be chunked")]
    LogitProjectionRejected(#[source] DenseProjectionKernelsError),
    #[error("a chunk of the vocabulary logit projection cannot be launched")]
    LogitChunkNotLaunched(#[source] DenseProjectionKernelsError),
    #[error("a logit chunk reads rows outside its input rows")]
    LogitChunkOutsideInputRows(#[source] CudaDeviceRegionError),
    #[error("the highest-logit rows of a logit chunk cannot be used")]
    HighestLogitRowsRejected(#[source] LogitArgmaxKernelsError),
    #[error("a logit argmax kernel cannot be launched")]
    LogitArgmaxKernelNotLaunched(#[source] LogitArgmaxKernelsError),
}
