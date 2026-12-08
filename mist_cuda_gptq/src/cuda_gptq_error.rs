use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;

use crate::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;

#[derive(Debug, Error)]
pub enum CudaGptqError {
    #[error("the GPTQ arena of {capacity:?} does not fit usize bytes")]
    ArenaByteCountOverflow { capacity: CudaGptqSolverCapacity },
    #[error("the GPTQ arena cannot hold its regions")]
    ArenaNotCarved(#[source] CudaDeviceRegionError),
    #[error("the device cannot allocate the GPTQ arena")]
    ArenaNotAllocated(#[source] CudaDriverError),
    #[error("the device does not free the GPTQ arena")]
    ArenaNotFreed(#[source] CudaDriverError),
    #[error("the Cholesky diagonal block cannot be factored")]
    CholeskyDiagonalBlockNotFactored(#[source] CudaGptqKernelsError),
    #[error("the Cholesky panel cannot be solved")]
    CholeskyPanelNotSolved(#[source] CudaGptqKernelsError),
    #[error("the Cholesky trailing rows cannot be updated")]
    CholeskyTrailingRowsNotUpdated(#[source] CudaGptqKernelsError),
    #[error("the quantized codes cannot be downloaded")]
    CodesNotDownloaded(#[source] CudaDriverError),
    #[error("the GPTQ kernels cannot be loaded")]
    KernelsNotLoaded(#[source] CudaGptqKernelsError),
    #[error("the GPTQ kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] CudaGptqKernelsError),
    #[error("the column count does not fit u32")]
    ColumnCountExceedsU32(#[source] TryFromIntError),
    #[error("a column of the act order does not fit u32")]
    ColumnIndexExceedsU32(#[source] TryFromIntError),
    #[error("the columns by position cannot be uploaded")]
    ColumnOfEachPositionNotUploaded(#[source] CudaDriverError),
    #[error("the columns per scale do not fit u32")]
    ColumnsPerScaleExceedsU32(#[source] TryFromIntError),
    #[error("the GPTQ pending_updates cannot be accumulated")]
    PendingUpdatesNotAccumulated(#[source] CudaGptqKernelsError),
    #[error("the GPTQ pending_updates cannot be zeroed")]
    PendingUpdatesNotZeroed(#[source] CudaDriverError),
    #[error("the group scales cannot be uploaded")]
    GroupScalesNotUploaded(#[source] CudaDriverError),
    #[error("the failed pivot row cannot be read")]
    FailedPivotRowNotRead(#[source] CudaDriverError),
    #[error("the failed pivot row cannot be reset")]
    FailedPivotRowNotReset(#[source] CudaDriverError),
    #[error("pivot row {row} that failed lies outside the columns")]
    FailedPivotRowOutsideColumns { row: u32 },
    #[error("the GPTQ block cannot be swept")]
    GptqBlockNotSwept(#[source] CudaGptqKernelsError),
    #[error(
        "the grid holds {group_scale_count} group scales, not {scales_per_row} for each of {row_count} rows"
    )]
    GroupScaleCountNotScalesPerRowTimesRows {
        group_scale_count: usize,
        row_count: usize,
        scales_per_row: usize,
    },
    #[error("the Hessian is not positive definite at column {column} after damping")]
    HessianNotPositiveDefinite { column: usize },
    #[error("the rounded Hessian is not whole f32 values")]
    HessianBytesNotWholeFloats,
    #[error("the rounded Hessian cannot be downloaded")]
    HessianNotDownloaded(#[source] CudaDriverError),
    #[error("the f64 Gram matrix cannot be rounded to f32")]
    HessianNotConvertedToFloats(#[source] CudaGptqKernelsError),
    #[error("the permuted Hessian cannot be uploaded")]
    HessianNotUploaded(#[source] CudaDriverError),
    #[error("the {column_count} x {column_count} Hessian holds more elements than u32 counts")]
    HessianElementsExceedU32 { column_count: NonZeroU32 },
    #[error("the {element_count} float Hessian elements do not fit memory-sized byte counts")]
    HessianBytesExceedUsize { element_count: NonZeroU32 },
    #[error("the row count does not fit u32")]
    RowCountExceedsU32(#[source] TryFromIntError),
    #[error("the scales per row do not fit u32")]
    ScalesPerRowExceedsU32(#[source] TryFromIntError),
    #[error(
        "the weights have {weight_column_count} columns where the Hessian has {hessian_column_count}"
    )]
    WeightColumnsDifferFromHessian {
        weight_column_count: usize,
        hessian_column_count: usize,
    },
    #[error("the position-major weights cannot be uploaded")]
    WeightsNotUploaded(#[source] CudaDriverError),
}
