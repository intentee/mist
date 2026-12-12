#[cfg(target_os = "linux")]
use std::io;

use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum RoutedExpertsKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the routed-experts kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error(
        "the mixture-of-experts limits of the routed-experts kernels cannot be written for the library"
    )]
    MixtureOfExpertsLimitsNotWritten(#[source] io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the NVFP4 expert tile of the routed-experts kernels cannot be written for the library"
    )]
    Nvfp4ExpertTileNotWritten(#[source] io::Error),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
