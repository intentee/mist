use thiserror::Error;

use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_dfloat11_kernels::dfloat11_kernels_error::Dfloat11KernelsError;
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

#[derive(Debug, Error)]
pub enum KernelFamiliesError {
    #[error("the embedding lookup kernels cannot be loaded")]
    EmbeddingLookupKernelsNotLoaded(#[source] EmbeddingLookupKernelsError),
    #[error("the embedding lookup kernels cannot be unloaded")]
    EmbeddingLookupKernelsNotUnloaded(#[source] EmbeddingLookupKernelsError),
    #[error("the activation quantization kernels cannot be loaded")]
    ActivationQuantizationKernelsNotLoaded(#[source] ActivationQuantizationKernelsError),
    #[error("the activation quantization kernels cannot be unloaded")]
    ActivationQuantizationKernelsNotUnloaded(#[source] ActivationQuantizationKernelsError),
    #[error("the dense projection kernels cannot be loaded")]
    DenseProjectionKernelsNotLoaded(#[source] DenseProjectionKernelsError),
    #[error("the dense projection kernels cannot be unloaded")]
    DenseProjectionKernelsNotUnloaded(#[source] DenseProjectionKernelsError),
    #[error("the DFloat11 kernels cannot be loaded")]
    Dfloat11KernelsNotLoaded(#[source] Dfloat11KernelsError),
    #[error("the DFloat11 kernels cannot be unloaded")]
    Dfloat11KernelsNotUnloaded(#[source] Dfloat11KernelsError),
    #[error("the routed-experts kernels cannot be loaded")]
    RoutedExpertsKernelsNotLoaded(#[source] RoutedExpertsKernelsError),
    #[error("the routed-experts kernels cannot be unloaded")]
    RoutedExpertsKernelsNotUnloaded(#[source] RoutedExpertsKernelsError),
    #[error("the gated delta rule kernels cannot be loaded")]
    GatedDeltaRuleKernelsNotLoaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the gated delta rule kernels cannot be unloaded")]
    GatedDeltaRuleKernelsNotUnloaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the logit argmax kernels cannot be loaded")]
    LogitArgmaxKernelsNotLoaded(#[source] LogitArgmaxKernelsError),
    #[error("the logit argmax kernels cannot be unloaded")]
    LogitArgmaxKernelsNotUnloaded(#[source] LogitArgmaxKernelsError),
    #[error("the logit sampling kernels cannot be loaded")]
    LogitSamplingKernelsNotLoaded(#[source] LogitSamplingKernelsError),
    #[error("the logit sampling kernels cannot be unloaded")]
    LogitSamplingKernelsNotUnloaded(#[source] LogitSamplingKernelsError),
    #[error("the SwiGLU kernels cannot be loaded")]
    SwigluKernelsNotLoaded(#[source] SwigluKernelsError),
    #[error("the SwiGLU kernels cannot be unloaded")]
    SwigluKernelsNotUnloaded(#[source] SwigluKernelsError),
    #[error("the normalization kernels cannot be loaded")]
    NormalizationKernelsNotLoaded(#[source] NormalizationKernelsError),
    #[error("the normalization kernels cannot be unloaded")]
    NormalizationKernelsNotUnloaded(#[source] NormalizationKernelsError),
    #[error("the Qwen4 hyper-connection kernels cannot be loaded")]
    Qwen4HyperConnectionKernelsNotLoaded(#[source] Qwen4HyperConnectionKernelsError),
    #[error("the Qwen4 hyper-connection kernels cannot be unloaded")]
    Qwen4HyperConnectionKernelsNotUnloaded(#[source] Qwen4HyperConnectionKernelsError),
    #[error("the Qwen4 MoE kernels cannot be loaded")]
    Qwen4MoeKernelsNotLoaded(#[source] Qwen4MoeKernelsError),
    #[error("the Qwen4 MoE kernels cannot be unloaded")]
    Qwen4MoeKernelsNotUnloaded(#[source] Qwen4MoeKernelsError),
    #[error("the Qwen4 MTP chain kernels cannot be loaded")]
    Qwen4MtpChainKernelsNotLoaded(#[source] Qwen4MtpChainKernelsError),
    #[error("the Qwen4 MTP chain kernels cannot be unloaded")]
    Qwen4MtpChainKernelsNotUnloaded(#[source] Qwen4MtpChainKernelsError),
    #[error("the Qwen4 PLE kernels cannot be loaded")]
    Qwen4PleKernelsNotLoaded(#[source] Qwen4PleKernelsError),
    #[error("the Qwen4 PLE kernels cannot be unloaded")]
    Qwen4PleKernelsNotUnloaded(#[source] Qwen4PleKernelsError),
    #[error("the Qwen4 sparse attention kernels cannot be loaded")]
    Qwen4SparseAttentionKernelsNotLoaded(#[source] Qwen4SparseAttentionKernelsError),
    #[error("the Qwen4 sparse attention kernels cannot be unloaded")]
    Qwen4SparseAttentionKernelsNotUnloaded(#[source] Qwen4SparseAttentionKernelsError),
}
