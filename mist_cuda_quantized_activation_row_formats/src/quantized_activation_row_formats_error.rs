use thiserror::Error;

use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

#[derive(Debug, Error)]
pub enum QuantizedActivationRowFormatsError<TArgument> {
    #[error("a buffer argument of quantized activation rows cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<TArgument>),
    #[error(
        "the {argument:?} of NVFP4 rows is not on {VECTOR_ACCESS_BYTES}-byte boundaries, which its 16-byte vector loads and stores need"
    )]
    Nvfp4ArgumentNotOnSixteenByteBoundaries { argument: TArgument },
    #[error(
        "{row_count} NVFP4 rows of {column_count} columns hold more 16-element blocks than fit u32"
    )]
    Nvfp4BlockCountExceedsU32 { row_count: u32, column_count: u32 },
}
