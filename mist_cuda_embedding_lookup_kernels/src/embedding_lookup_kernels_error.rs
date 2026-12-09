use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;
use crate::embedding_lookup_kernel::EmbeddingLookupKernel;

#[derive(Debug, Error)]
pub enum EmbeddingLookupKernelsError {
    #[error("a buffer argument of an embedding lookup cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<EmbeddingLookupBufferArgument>),
    #[error("an embedding lookup kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<EmbeddingLookupKernel>),
    #[error("the embedding lookup kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<EmbeddingLookupKernel>),
    #[error("the embedding lookup kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<EmbeddingLookupKernel>),
}
