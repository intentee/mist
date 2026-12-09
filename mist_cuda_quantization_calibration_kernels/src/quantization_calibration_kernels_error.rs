use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::quantization_calibration_buffer_argument::QuantizationCalibrationBufferArgument;
use crate::quantization_calibration_kernel::QuantizationCalibrationKernel;

#[derive(Debug, Error)]
pub enum QuantizationCalibrationKernelsError {
    #[error(
        "the Gram matrix of accumulate_upper_triangle_of_column_gram at device pointer {device_pointer} is not 8-byte aligned for its f64 sums"
    )]
    AccumulateUpperTriangleOfColumnGramGramNotF64Aligned { device_pointer: u64 },
    #[error(
        "accumulate_upper_triangle_of_column_gram accumulates tiles of {tile_columns} columns, so its {column_count} columns must be whole tiles"
    )]
    AccumulateUpperTriangleOfColumnGramColumnsNotWholeTiles {
        column_count: u32,
        tile_columns: u32,
    },
    #[error("a buffer argument of a quantization calibration cannot be used")]
    BufferArgumentRejected(
        #[source] KernelBufferArgumentCheckError<QuantizationCalibrationBufferArgument>,
    ),
    #[error("a quantization calibration kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<QuantizationCalibrationKernel>),
    #[error("the quantization calibration kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<QuantizationCalibrationKernel>),
    #[error("the quantization calibration kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<QuantizationCalibrationKernel>),
}
