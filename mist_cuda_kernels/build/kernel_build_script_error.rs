use thiserror::Error;

#[cfg(target_os = "linux")]
use mist_cuda_build::cuda_build_error::CudaBuildError;

#[derive(Debug, Error)]
pub enum KernelBuildScriptError {
    #[cfg(target_os = "linux")]
    #[error("the shapes of the quantization kernels cannot be written for the library")]
    OfflineQuantizationKernelShapesNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("a CUDA kernel cannot be compiled")]
    KernelNotCompiled(#[source] CudaBuildError),
    #[cfg(target_os = "linux")]
    #[error("the function names of the CUDA kernels cannot be written for the library")]
    KernelFunctionNamesNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the CUDA version of the kernels cannot be written for the library")]
    KernelsCudaToolkitVersionNotWritten(#[source] std::io::Error),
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
    #[error("the tiling of the attention kernels cannot be written for the library")]
    AttentionTilingNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the block thread limit of the kernels cannot be written for the library")]
    MaxThreadsPerBlockNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the mixture-of-experts limits of the kernels cannot be written for the library")]
    MixtureOfExpertsLimitsNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the output segment count of the segmented projection kernels cannot be written for the library"
    )]
    SplitOutputSegmentCountNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the chain segment count of the tensor-core projection kernels cannot be written for the library"
    )]
    MmaChainSegmentCountNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the BF16 elements per vector load of the kernels cannot be written for the library")]
    Bf16ElementsPerVectorLoadNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the most columns per thread of the add-and-RMS-norm kernels cannot be written for the library"
    )]
    AddRmsNormMaxColumnsPerThreadNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the most vectors per thread of the FP8 E4M3 token quantization kernel cannot be written for the library"
    )]
    Fp8E4m3TokenQuantizationMaxInputVectorsPerThreadNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error(
        "the row-group height of the projection rows kernels cannot be written for the library"
    )]
    ProjectionRowsKernelRowsPerGroupNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the projection tile of the row-tile kernels cannot be written for the library")]
    ProjectionTileNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the directory of the kernels package cannot be read")]
    PackageDirectoryNotKnown(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the clang compile commands of the kernels cannot be serialized")]
    CompileCommandsNotSerialized(#[source] serde_json::Error),
    #[cfg(target_os = "linux")]
    #[error("the clang compile commands of the kernels cannot be written")]
    CompileCommandsNotWritten(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the directory of nvcc's temporary files cannot be created before compiling")]
    NvccTemporaryDirectoryNotCreated(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("the directory of nvcc's temporary files cannot be removed after compiling")]
    NvccTemporaryDirectoryNotRemoved(#[source] std::io::Error),
    #[cfg(target_os = "linux")]
    #[error("cargo did not set OUT_DIR for the build script")]
    OutDirNotSet,
}
