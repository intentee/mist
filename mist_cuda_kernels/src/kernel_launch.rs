use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;

#[derive(Clone, Debug, PartialEq)]
pub enum KernelLaunch<TCount = NonZeroU32> {
    ActivationQuantization(ActivationQuantizationLaunch<TCount>),
    EmbeddingLookup(EmbeddingLookupLaunch<TCount>),
    Normalization(NormalizationLaunch<TCount>),
    Swiglu(SwigluLaunch<TCount>),
    QuantizationCalibration(QuantizationCalibrationLaunch<TCount>),
    PagedAttention(PagedAttentionLaunch<TCount>),
    GatedDeltaRule(GatedDeltaRuleLaunch<TCount>),
    RoutedExperts(RoutedExpertsLaunch<TCount>),
    DenseProjection(Box<DenseProjectionLaunch<TCount>>),
}
