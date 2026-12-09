use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum LogitArgmaxKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the logit argmax kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
