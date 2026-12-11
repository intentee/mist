use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernel::Qwen4HyperConnectionKernel;

#[derive(Debug, Error)]
pub enum Qwen4HyperConnectionKernelsError {
    #[error("Qwen4 hyper-connection buffer argument validation failed")]
    BufferArgumentRejected(
        #[source] KernelBufferArgumentCheckError<Qwen4HyperConnectionBufferArgument>,
    ),
    #[error("Qwen4 hyper-connection kernel grid count overflows u32")]
    GridCountOverflow,
    #[error("Qwen4 hyper-connection CUDA kernels could not be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Qwen4HyperConnectionKernel>),
    #[error("Qwen4 hyper-connection CUDA kernel launch failed")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Qwen4HyperConnectionKernel>),
    #[error("Qwen4 hyper-connection CUDA kernels could not be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Qwen4HyperConnectionKernel>),
}
