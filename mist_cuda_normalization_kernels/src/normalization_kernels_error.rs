use std::num::NonZeroU32;

use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

use crate::normalization_buffer_argument::NormalizationBufferArgument;
use crate::normalization_kernel::NormalizationKernel;

#[derive(Debug, Error)]
pub enum NormalizationKernelsError {
    #[error(
        "the NVFP4 row bytes of add_rms_norm_and_quantize_nvfp4_rows are of {row_bytes_column_count} columns, not the normalized rows' {norm_column_count}"
    )]
    AddRmsNormAndQuantizeNvfp4RowBytesNotOfNormColumns {
        norm_column_count: NonZeroU32,
        row_bytes_column_count: NonZeroU32,
    },
    #[error("a buffer argument of a normalization cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<NormalizationBufferArgument>),
    #[error("a normalization kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<NormalizationKernel>),
    #[error("the normalization kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<NormalizationKernel>),
    #[error("the normalization kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<NormalizationKernel>),
    #[error("the quantized rows of a normalization cannot be used")]
    QuantizedActivationRowsRejected(
        #[source] QuantizedActivationRowFormatsError<NormalizationBufferArgument>,
    ),
    #[error("the {argument:?} of {kernel:?} is not aligned to {alignment_bytes} bytes")]
    RmsNormArgumentNotVectorAligned {
        kernel: NormalizationKernel,
        argument: NormalizationBufferArgument,
        alignment_bytes: u32,
    },
    #[error(
        "{kernel:?} reads rows of {column_count} columns, not whole vectors of {columns_per_vector}"
    )]
    RmsNormColumnCountNotWholeVectors {
        kernel: NormalizationKernel,
        column_count: u32,
        columns_per_vector: u32,
    },
    #[error(
        "{kernel:?} holds at most {max_column_count} columns of a row per block, fewer than the row's {column_count}"
    )]
    RmsNormColumnsPastBlockCapacity {
        kernel: NormalizationKernel,
        column_count: u32,
        max_column_count: u32,
    },
}
