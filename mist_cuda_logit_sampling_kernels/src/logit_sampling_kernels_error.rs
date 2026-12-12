use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::logit_sampling_buffer_argument::LogitSamplingBufferArgument;
use crate::logit_sampling_kernel::LogitSamplingKernel;

#[derive(Debug, Error)]
pub enum LogitSamplingKernelsError {
    #[error("a buffer argument of a logit sampling launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<LogitSamplingBufferArgument>),
    #[error("sampled logit record buffer has invalid byte length or unknown status {status}")]
    InvalidSampledRecord { status: u32 },
    #[error("a logit sampling kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<LogitSamplingKernel>),
    #[error("the logit sampling kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<LogitSamplingKernel>),
    #[error("the logit sampling kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<LogitSamplingKernel>),
}
