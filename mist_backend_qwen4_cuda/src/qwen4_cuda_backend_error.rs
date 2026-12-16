use std::io;

use thiserror::Error;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_dfloat11_kernels::dfloat11_kernels_error::Dfloat11KernelsError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels_error::LogitArgmaxKernelsError;
use mist_cuda_logit_sampling_kernels::logit_sampling_kernels_error::LogitSamplingKernelsError;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_kernels_error::Qwen4MoeKernelsError;
use mist_cuda_qwen4_mtp_chain_kernels::qwen4_mtp_chain_kernels_error::Qwen4MtpChainKernelsError;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels_error::Qwen4PleKernelsError;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;
use mist_dfloat11::dfloat11_error::Dfloat11Error;
use mist_qwen4_host_ngram_table::qwen4_host_ngram_table_error::Qwen4HostNgramTableError;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_error::Qwen4NgramHashError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;

/// Error returned when loading, executing, or unloading the Qwen4 CUDA backend.
#[derive(Debug, Error)]
pub enum Qwen4CudaBackendError {
    #[error("activation quantization kernel failed")]
    ActivationQuantizationKernel(#[source] ActivationQuantizationKernelsError),
    #[error("byte size calculation overflowed")]
    ByteSizeOverflow,
    #[error("checkpoint tensor `{name}` invalid: {reason}")]
    CheckpointTensorInvalid { name: String, reason: &'static str },
    #[error("checkpoint tensor `{name}` unreadable")]
    CheckpointTensorUnreadable {
        name: String,
        #[source]
        source: Box<SafetensorsCheckpointError>,
    },
    #[error("CUDA device region carving failed")]
    CudaDeviceRegion(#[source] CudaDeviceRegionError),
    #[error("CUDA driver call failed")]
    CudaDriver(#[source] CudaDriverError),
    #[error("dense projection kernel failed")]
    DenseProjectionKernel(#[source] DenseProjectionKernelsError),
    #[error("DFloat11 weight encoding failed")]
    Dfloat11Encoding(#[source] Dfloat11Error),
    #[error("DFloat11 decompression kernel failed")]
    Dfloat11Kernel(#[source] Dfloat11KernelsError),
    #[error("embedding lookup kernel failed")]
    EmbeddingLookupKernel(#[source] EmbeddingLookupKernelsError),
    #[error("logit row is not finite or has no allowed token")]
    InvalidLogits(#[source] FiniteLogitsError),
    #[error("gated delta-rule kernel failed")]
    GatedDeltaRuleKernel(#[source] GatedDeltaRuleKernelsError),
    #[error("highest-logit row decoding failed")]
    HighestLogitDecoding(#[source] HighestVocabularyLogitRowError),
    #[error("host PLE n-gram table failed")]
    HostNgramTable(#[source] Qwen4HostNgramTableError),
    #[error("hyper-connection kernel failed")]
    HyperConnectionKernel(#[source] Qwen4HyperConnectionKernelsError),
    #[error("invalid Qwen4 backend configuration: {reason}")]
    InvalidConfiguration { reason: &'static str },
    #[error("invalid step input: {reason}")]
    InvalidStep { reason: &'static str },
    #[error("logit argmax kernel failed")]
    LogitArgmaxKernel(#[source] LogitArgmaxKernelsError),
    #[error("logit sampling kernel failed")]
    LogitSamplingKernel(#[source] LogitSamplingKernelsError),
    #[error("mixture-of-experts kernel failed")]
    MoeKernel(#[source] Qwen4MoeKernelsError),
    #[error("MTP chain kernel failed")]
    MtpChainKernel(#[source] Qwen4MtpChainKernelsError),
    #[error("PLE n-gram hash setup failed")]
    NgramHash(#[source] Qwen4NgramHashError),
    #[error("normalization kernel failed")]
    NormalizationKernel(#[source] NormalizationKernelsError),
    #[error("PLE kernel failed")]
    PleKernel(#[source] Qwen4PleKernelsError),
    #[error("routed experts kernel failed")]
    RoutedExpertsKernel(#[source] RoutedExpertsKernelsError),
    #[error("sparse attention kernel failed")]
    SparseAttentionKernel(#[source] Qwen4SparseAttentionKernelsError),
    #[error("`SwiGLU` kernel failed")]
    SwigluKernel(#[source] SwigluKernelsError),
    #[error("worker thread could not be spawned")]
    WorkerThreadSpawnFailed(#[source] io::Error),
}
