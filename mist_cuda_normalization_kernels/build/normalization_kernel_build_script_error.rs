#[cfg(target_os = "linux")]
use std::io;

use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum NormalizationKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the normalization kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
    #[cfg(target_os = "linux")]
    #[error("the RMS norm vectors per thread cannot be written for the crate")]
    RmsNormMaxVectorsPerThreadNotWritten(#[source] io::Error),
}
