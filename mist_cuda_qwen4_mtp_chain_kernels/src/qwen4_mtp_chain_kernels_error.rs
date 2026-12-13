use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::qwen4_mtp_chain_buffer_argument::Qwen4MtpChainBufferArgument;
use crate::qwen4_mtp_chain_kernel::Qwen4MtpChainKernel;

#[derive(Debug, Error)]
pub enum Qwen4MtpChainKernelsError {
    #[error("Qwen4 MTP chain buffer argument validation failed")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<Qwen4MtpChainBufferArgument>),
    #[error("Qwen4 MTP chain CUDA kernels could not be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Qwen4MtpChainKernel>),
    #[error("Qwen4 MTP chain CUDA kernel launch failed")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Qwen4MtpChainKernel>),
    #[error("Qwen4 MTP chain CUDA kernels could not be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Qwen4MtpChainKernel>),
}
