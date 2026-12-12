#[cfg(target_os = "linux")]
use std::io;

use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum ActivationQuantizationKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error(
        "the FP8 E4M3 token quantization input vectors per thread cannot be written for the crate"
    )]
    Fp8E4m3TokenQuantizationMaxInputVectorsPerThreadNotWritten(#[source] io::Error),
    #[cfg(target_os = "linux")]
    #[error("the activation quantization kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
