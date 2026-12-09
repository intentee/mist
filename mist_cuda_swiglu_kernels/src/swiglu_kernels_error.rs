use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

use crate::swiglu_buffer_argument::SwigluBufferArgument;
use crate::swiglu_kernel::SwigluKernel;

#[derive(Debug, Error)]
pub enum SwigluKernelsError {
    #[error("a buffer argument of a SwiGLU cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<SwigluBufferArgument>),
    #[error("a SwiGLU kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<SwigluKernel>),
    #[error("the SwiGLU kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<SwigluKernel>),
    #[error("the SwiGLU kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<SwigluKernel>),
    #[error("the quantized rows of a SwiGLU cannot be used")]
    QuantizedActivationRowsRejected(
        #[source] QuantizedActivationRowFormatsError<SwigluBufferArgument>,
    ),
    #[error(
        "swiglu_and_quantize_nvfp4_rows loads whole vectors and stores whole code vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned { argument: SwigluBufferArgument },
    #[error(
        "swiglu_rows needs {column_block_count} blocks of columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    SwigluRowsColumnBlocksPastGridLimit {
        column_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "swiglu_rows loads {columns_per_vector} columns at a time, so its {column_count} columns must be a whole number of such vectors"
    )]
    SwigluRowsColumnCountNotWholeVectors {
        column_count: u32,
        columns_per_vector: u32,
    },
    #[error(
        "swiglu_rows loads whole vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluRowsArgumentNotVectorAligned { argument: SwigluBufferArgument },
}
