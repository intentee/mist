use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum KernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("the CUDA version of the kernels cannot be written for the library")]
    KernelsCudaToolkitVersionNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the output segment count of the segmented projection kernels cannot be written for the library"
    )]
    SplitOutputSegmentCountNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
