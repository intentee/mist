use std::io;

use thiserror::Error;

#[cfg(feature = "cuda")]
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
#[cfg(feature = "cuda")]
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
#[cfg(feature = "cuda")]
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
#[cfg(feature = "cuda")]
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_qwen4_moe_kernels::qwen4_moe_kernels_error::Qwen4MoeKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels_error::Qwen4PleKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
#[cfg(feature = "cuda")]
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;
#[cfg(feature = "cuda")]
use mist_qwen4_ngram_hash::qwen4_ngram_hash_error::Qwen4NgramHashError;
#[cfg(feature = "cuda")]
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

/// Failure while building, evaluating, or reading a Qwen4 BF16 reference logit fixture.
#[derive(Debug, Error)]
pub enum Bf16ReferenceFixtureError {
    #[cfg(feature = "cuda")]
    #[error("checkpoint tensor `{name}` cannot be read")]
    CheckpointTensor {
        name: String,
        #[source]
        source: Box<SafetensorsCheckpointError>,
    },
    #[cfg(feature = "cuda")]
    #[error("CUDA device region failed")]
    CudaDeviceRegion(#[source] CudaDeviceRegionError),
    #[cfg(feature = "cuda")]
    #[error("CUDA driver failed")]
    CudaDriver(#[source] CudaDriverError),
    #[cfg(feature = "cuda")]
    #[error("dense projection kernel failed")]
    DenseProjectionKernel(#[source] DenseProjectionKernelsError),
    #[cfg(feature = "cuda")]
    #[error("embedding lookup kernel failed")]
    EmbeddingLookupKernel(#[source] EmbeddingLookupKernelsError),
    #[error("fixture file I/O failed")]
    FixtureIo(#[source] io::Error),
    #[error("fixture JSON serialization or parsing failed")]
    FixtureJson(#[source] serde_json::Error),
    #[cfg(feature = "cuda")]
    #[error("gated delta rule kernel failed")]
    GatedDeltaRuleKernel(#[source] GatedDeltaRuleKernelsError),
    #[cfg(feature = "cuda")]
    #[error("hyper-connection kernel failed")]
    HyperConnectionKernel(#[source] Qwen4HyperConnectionKernelsError),
    #[error("invalid evaluation input: {reason}")]
    InvalidInput { reason: &'static str },
    #[cfg(feature = "cuda")]
    #[error("CUDA kernel families failed")]
    KernelFamilies(#[source] KernelFamiliesError),
    #[cfg(feature = "cuda")]
    #[error("MoE kernel failed")]
    MoeKernel(#[source] Qwen4MoeKernelsError),
    #[cfg(feature = "cuda")]
    #[error("PLE n-gram hash failed")]
    NgramHash(#[source] Qwen4NgramHashError),
    #[cfg(feature = "cuda")]
    #[error("normalization kernel failed")]
    NormalizationKernel(#[source] NormalizationKernelsError),
    #[cfg(feature = "cuda")]
    #[error("PLE kernel failed")]
    PleKernel(#[source] Qwen4PleKernelsError),
    #[cfg(feature = "cuda")]
    #[error("routed experts kernel failed")]
    RoutedExpertsKernel(#[source] RoutedExpertsKernelsError),
    #[cfg(feature = "cuda")]
    #[error("sparse attention kernel failed")]
    SparseAttentionKernel(#[source] Qwen4SparseAttentionKernelsError),
    #[cfg(feature = "cuda")]
    #[error("SwiGLU kernel failed")]
    SwigluKernel(#[source] SwigluKernelsError),
}
