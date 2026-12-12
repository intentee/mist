use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::qwen4_moe_buffer_argument::Qwen4MoeBufferArgument;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;

/// Errors returned while loading, validating, launching, or unloading Qwen4 mixture-of-experts kernels.
#[derive(Debug, Error)]
pub enum Qwen4MoeKernelsError {
    #[error("a buffer argument of a Qwen4 MoE kernel was rejected")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<Qwen4MoeBufferArgument>),
    #[error("the Qwen4 MoE routing geometry is unsupported: {reason}")]
    RoutingGeometryUnsupported { reason: &'static str },
    #[error("the Qwen4 MoE kernel family cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Qwen4MoeKernel>),
    #[error("a Qwen4 MoE kernel cannot be launched")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Qwen4MoeKernel>),
    #[error("the Qwen4 MoE kernel family cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Qwen4MoeKernel>),
}
