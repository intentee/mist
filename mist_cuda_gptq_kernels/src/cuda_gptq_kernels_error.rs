use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

use crate::gptq_buffer_argument::GptqBufferArgument;
use crate::gptq_kernel::GptqKernel;

#[derive(Debug, Error)]
pub enum CudaGptqKernelsError {
    #[error(
        "accumulate_gptq_block_errors_into_pending_updates folds positions {block_start}..{block_end}, which hold no column"
    )]
    AccumulateGptqBlockErrorsIntoPendingUpdatesBlockEmpty { block_start: u32, block_end: u32 },
    #[error(
        "accumulate_gptq_block_errors_into_pending_updates folds positions {block_start}..{block_end}, outside its {column_count} columns"
    )]
    AccumulateGptqBlockErrorsIntoPendingUpdatesBlockOutsideColumns {
        block_start: u32,
        block_end: u32,
        column_count: u32,
    },
    #[error(
        "the Cholesky block {block_start}..{block_end} is not a block of at most {block_columns} columns of the {column_count}-column matrix"
    )]
    CholeskyBlockOutsideMatrix {
        block_start: u32,
        block_end: u32,
        column_count: u32,
        block_columns: u32,
    },
    #[error(
        "the Cholesky block ending at column {block_end} leaves no trailing columns to solve or update"
    )]
    CholeskyBlockWithoutTrailingColumns { block_end: u32 },
    #[error(
        "the doubles of round_doubles_to_floats at device pointer {device_pointer} are not 8-byte aligned"
    )]
    RoundDoublesToFloatsDoublesNotF64Aligned { device_pointer: u64 },
    #[error(
        "sweep_gptq_column_block sweeps positions {block_start}..{block_end}, which hold no column"
    )]
    SweepGptqColumnBlockEmpty { block_start: u32, block_end: u32 },
    #[error(
        "sweep_gptq_column_block sweeps positions {block_start}..{block_end}, outside its {column_count} columns"
    )]
    SweepGptqColumnBlockOutsideColumns {
        block_start: u32,
        block_end: u32,
        column_count: u32,
    },
    #[error(
        "sweep_gptq_column_block covers {column_count} columns with {scales_per_row} scales of {columns_per_scale} columns per row, which do not cover them"
    )]
    SweepGptqColumnBlockScalesNotCoveringColumns {
        column_count: u32,
        scales_per_row: u32,
        columns_per_scale: u32,
    },
    #[error(
        "the {argument:?} buffer of {allocation_byte_count} bytes holds less than its {required_byte_count} bytes"
    )]
    BufferTooSmall {
        argument: GptqBufferArgument,
        required_byte_count: usize,
        allocation_byte_count: usize,
    },
    #[error("the bytes the {argument:?} buffer must hold do not fit usize")]
    BufferRequiredByteCountOverflow { argument: GptqBufferArgument },
    #[error("the context of the GPTQ kernels cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
    #[error("{kernel:?} is not among the loaded GPTQ kernels")]
    KernelAbsentFromLoadedKernels { kernel: GptqKernel },
    #[error("the {kernel:?} function is not in its module")]
    KernelFunctionNotFound {
        kernel: GptqKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} module cannot be loaded")]
    KernelModuleNotLoaded {
        kernel: GptqKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} module cannot be unloaded")]
    KernelModuleNotUnloaded {
        kernel: GptqKernel,
        source: CudaDriverError,
    },
    #[error("{kernel:?} did not complete")]
    KernelNotCompleted {
        kernel: GptqKernel,
        source: CudaDriverError,
    },
    #[error("{kernel:?} cannot be launched")]
    KernelNotLaunched {
        kernel: GptqKernel,
        source: CudaDriverError,
    },
}
