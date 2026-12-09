use thiserror::Error;

use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels_error::LogitArgmaxKernelsError;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;

#[derive(Debug, Error)]
pub enum KernelFamiliesError {
    #[error("the primary context of the device cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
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
    #[error("the routed-experts kernels cannot be loaded")]
    RoutedExpertsKernelsNotLoaded(#[source] RoutedExpertsKernelsError),
    #[error("the routed-experts kernels cannot be unloaded")]
    RoutedExpertsKernelsNotUnloaded(#[source] RoutedExpertsKernelsError),
    #[error("the gated delta rule kernels cannot be loaded")]
    GatedDeltaRuleKernelsNotLoaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the gated delta rule kernels cannot be unloaded")]
    GatedDeltaRuleKernelsNotUnloaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the paged attention kernels cannot be loaded")]
    PagedAttentionKernelsNotLoaded(#[source] PagedAttentionKernelsError),
    #[error("the paged attention kernels cannot be unloaded")]
    PagedAttentionKernelsNotUnloaded(#[source] PagedAttentionKernelsError),
    #[error("the quantization calibration kernels cannot be loaded")]
    QuantizationCalibrationKernelsNotLoaded(#[source] QuantizationCalibrationKernelsError),
    #[error("the quantization calibration kernels cannot be unloaded")]
    QuantizationCalibrationKernelsNotUnloaded(#[source] QuantizationCalibrationKernelsError),
    #[error("the logit argmax kernels cannot be loaded")]
    LogitArgmaxKernelsNotLoaded(#[source] LogitArgmaxKernelsError),
    #[error("the logit argmax kernels cannot be unloaded")]
    LogitArgmaxKernelsNotUnloaded(#[source] LogitArgmaxKernelsError),
    #[error("the SwiGLU kernels cannot be loaded")]
    SwigluKernelsNotLoaded(#[source] SwigluKernelsError),
    #[error("the SwiGLU kernels cannot be unloaded")]
    SwigluKernelsNotUnloaded(#[source] SwigluKernelsError),
    #[error("the normalization kernels cannot be loaded")]
    NormalizationKernelsNotLoaded(#[source] NormalizationKernelsError),
    #[error("the normalization kernels cannot be unloaded")]
    NormalizationKernelsNotUnloaded(#[source] NormalizationKernelsError),
    #[error("the queued kernels did not complete")]
    QueuedKernelsNotCompleted { source: CudaDriverError },
}
