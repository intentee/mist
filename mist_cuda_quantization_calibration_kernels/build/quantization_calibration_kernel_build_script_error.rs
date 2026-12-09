use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum QuantizationCalibrationKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the column Gram kernel shapes cannot be written for the crate")]
    ColumnGramKernelShapesNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the quantization calibration kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
