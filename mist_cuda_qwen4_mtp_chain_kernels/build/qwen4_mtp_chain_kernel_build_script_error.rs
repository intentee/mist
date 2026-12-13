use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum Qwen4MtpChainKernelBuildScriptError {
    #[error("OUT_DIR is not set")]
    OutDirNotSet,
    #[cfg(target_os = "linux")]
    #[error("Qwen4 MTP chain CUDA kernel package could not be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
}
