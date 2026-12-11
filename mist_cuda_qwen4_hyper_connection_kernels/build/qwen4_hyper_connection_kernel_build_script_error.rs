use thiserror::Error;

#[derive(Debug, Error)]
pub enum Qwen4HyperConnectionKernelBuildScriptError {
    #[error("OUT_DIR is not set")]
    OutDirNotSet,
    #[cfg(target_os = "linux")]
    #[error("Qwen4 hyper-connection CUDA kernel package could not be built")]
    KernelPackageNotBuilt(#[source] mist_cuda_build::cuda_build_error::CudaBuildError),
}
