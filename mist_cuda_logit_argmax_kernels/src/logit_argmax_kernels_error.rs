use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::logit_argmax_buffer_argument::LogitArgmaxBufferArgument;
use crate::logit_argmax_kernel::LogitArgmaxKernel;

#[derive(Debug, Error)]
pub enum LogitArgmaxKernelsError {
    #[error("a buffer argument of a logit argmax cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<LogitArgmaxBufferArgument>),
    #[error("a logit argmax kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<LogitArgmaxKernel>),
    #[error("the logit argmax kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<LogitArgmaxKernel>),
    #[error("the logit argmax kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<LogitArgmaxKernel>),
    #[error("the resident thread capacity of the device cannot be queried")]
    ResidentThreadCapacityNotQueried(#[source] CudaDriverError),
}
