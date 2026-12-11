use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use crate::qwen4_ple_kernel::Qwen4PleKernel;

#[derive(Debug, Error)]
pub enum Qwen4PleKernelsError {
    #[error("Qwen4 PLE buffer argument validation failed")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<Qwen4PleBufferArgument>),
    #[error(
        "Qwen4 PLE dilated conv1d geometry unsupported (kernel_size={kernel_size}, dilation={dilation})"
    )]
    ConvGeometryUnsupported { kernel_size: u32, dilation: u32 },
    #[error("Qwen4 PLE kernel grid count overflows u32")]
    GridCountOverflow,
    #[error("Qwen4 PLE CUDA kernels could not be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Qwen4PleKernel>),
    #[error("Qwen4 PLE CUDA kernel launch failed")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Qwen4PleKernel>),
    #[error("Qwen4 PLE CUDA kernels could not be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Qwen4PleKernel>),
}
