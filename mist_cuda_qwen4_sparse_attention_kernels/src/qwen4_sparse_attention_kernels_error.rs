use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernel::Qwen4SparseAttentionKernel;

#[derive(Debug, Error)]
pub enum Qwen4SparseAttentionKernelsError {
    #[error("Qwen4 sparse attention buffer argument validation failed")]
    BufferArgumentRejected(
        #[source] KernelBufferArgumentCheckError<Qwen4SparseAttentionBufferArgument>,
    ),
    #[error("Qwen4 sparse attention geometry unsupported: {reason}")]
    GeometryUnsupported { reason: &'static str },
    #[error("Qwen4 sparse attention CUDA kernels could not be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Qwen4SparseAttentionKernel>),
    #[error("Qwen4 sparse attention CUDA kernel launch failed")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Qwen4SparseAttentionKernel>),
    #[error("Qwen4 sparse attention CUDA kernels could not be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Qwen4SparseAttentionKernel>),
}
