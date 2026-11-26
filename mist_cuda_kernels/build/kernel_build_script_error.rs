use thiserror::Error;

use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum KernelBuildScriptError {
    #[error("a CUDA kernel cannot be compiled")]
    KernelNotCompiled(#[source] CudaBuildError),
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
