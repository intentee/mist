use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::dfloat11_buffer_argument::Dfloat11BufferArgument;
use crate::dfloat11_kernel::Dfloat11Kernel;

/// Failure returned while loading, validating, launching, or unloading `DFloat11` CUDA kernels.
#[derive(Debug, Error)]
pub enum Dfloat11KernelsError {
    #[error("DFloat11 kernel buffer argument check failed")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<Dfloat11BufferArgument>),
    #[error("DFloat11 CUDA kernels could not be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<Dfloat11Kernel>),
    #[error("DFloat11 CUDA kernel launch failed")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<Dfloat11Kernel>),
    #[error("DFloat11 CUDA kernels could not be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<Dfloat11Kernel>),
}
