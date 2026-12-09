use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum GatedDeltaRuleKernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the tokens per chunk of the delta rule kernels cannot be written for the library")]
    DeltaRuleChunkTokensNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the warps per tile of the delta rule kernel cannot be written for the library")]
    DeltaRuleWarpsPerTileNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the tile columns of the delta rule kernel cannot be written for the library")]
    DeltaRuleTileColumnsNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the BF16 values of the smallest staged copy of the delta rule kernels cannot be written for the library"
    )]
    DeltaRuleBf16PerSmallestStagedCopyNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the bytes of the largest staged copy of the delta rule kernels cannot be written for the library"
    )]
    DeltaRuleLargestStagedCopyBytesNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the value heads per query-key head capacity of the delta rule kernels cannot be written for the library"
    )]
    DeltaRuleValueHeadsPerQueryKeyHeadCapacityNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the largest key dimension of a delta rule head cannot be written for the library")]
    DeltaRuleMaxKeyDimensionNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the tokens per chunk of the convolution kernel cannot be written for the library")]
    ConvolutionTokenChunkTokensNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the longest convolution kernel cannot be written for the library")]
    ConvolutionMaxKernelSizeNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the gated delta rule kernels cannot be built")]
    KernelPackageNotBuilt(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
