use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum PagedAttentionKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the paged attention kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
    #[cfg(target_os = "linux")]
    #[error("the attention tiling cannot be written for the crate")]
    AttentionTilingNotWritten(#[source] std::io::Error),
}
