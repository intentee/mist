use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

use crate::activation_quantization_buffer_argument::ActivationQuantizationBufferArgument;
use crate::activation_quantization_kernel::ActivationQuantizationKernel;

#[derive(Debug, Error)]
pub enum ActivationQuantizationKernelsError {
    #[error("a buffer argument of an activation quantization cannot be used")]
    BufferArgumentRejected(
        #[source] KernelBufferArgumentCheckError<ActivationQuantizationBufferArgument>,
    ),
    #[error("an activation quantization kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<ActivationQuantizationKernel>),
    #[error("the activation quantization kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<ActivationQuantizationKernel>),
    #[error("the activation quantization kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<ActivationQuantizationKernel>),
    #[error("the quantized rows of an activation quantization cannot be used")]
    QuantizedActivationRowsRejected(
        #[source] QuantizedActivationRowFormatsError<ActivationQuantizationBufferArgument>,
    ),
    #[error(
        "quantize_fp8_e4m3_token_rows loads and stores whole vectors, so {argument:?} must start, and its rows must fall, on vector boundaries"
    )]
    QuantizeFp8E4m3TokenRowsArgumentNotVectorAligned {
        argument: ActivationQuantizationBufferArgument,
    },
    #[error(
        "quantize_fp8_e4m3_token_rows loads {columns_per_vector} columns at a time, so its {column_count} columns must be a whole number of such vectors"
    )]
    QuantizeFp8E4m3TokenRowsColumnCountNotWholeVectors {
        column_count: u32,
        columns_per_vector: u32,
    },
    #[error(
        "a quantize_fp8_e4m3_token_rows block holds at most {max_column_count} columns of a row, fewer than the row's {column_count}"
    )]
    QuantizeFp8E4m3TokenRowsColumnsPastThreadBlockCapacity {
        column_count: u32,
        max_column_count: u32,
    },
}
