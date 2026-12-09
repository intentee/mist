use thiserror::Error;

use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;

#[derive(Debug, Error)]
pub enum CudaKernelsError {
    #[error("the counts of a round exceed the step capacity the launch list was validated at")]
    RoundCountsAboveStepCapacity(#[source] BatchDimensionExpressionsError),
    #[error("the launches the list queued did not complete")]
    QueuedLaunchesNotCompleted(#[source] KernelFamiliesError),
    #[error(
        "a listed dense projection launch names geometry {geometry_index}, which the round's planned dense projection launches do not hold"
    )]
    DenseProjectionGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a dense projection launch is invalid at the step capacity")]
    DenseProjectionLaunchInvalidAtStepCapacity(#[source] DenseProjectionKernelsError),
    #[error("the tensor maps of a dense projection launch cannot be recorded")]
    DenseProjectionTensorMapsNotEncoded(#[source] DenseProjectionKernelsError),
    #[error(
        "a listed embedding lookup names geometry {geometry_index}, which the round's planned embedding lookups do not hold"
    )]
    EmbeddingLookupGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("an embedding lookup is invalid at the step capacity")]
    EmbeddingLookupLaunchInvalidAtStepCapacity(#[source] EmbeddingLookupKernelsError),
    #[error(
        "a listed activation quantization names geometry {geometry_index}, which the round's planned activation quantizations do not hold"
    )]
    ActivationQuantizationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error(
        "a listed routed-experts launch names geometry {geometry_index}, which the round's planned routed-experts launches do not hold"
    )]
    RoutedExpertsGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a routed-experts launch is invalid at the step capacity")]
    RoutedExpertsLaunchInvalidAtStepCapacity(#[source] RoutedExpertsKernelsError),
    #[error(
        "a listed gated delta rule launch names geometry {geometry_index}, which the round's planned gated delta rule launches do not hold"
    )]
    GatedDeltaRuleGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a gated delta rule launch is invalid at the step capacity")]
    GatedDeltaRuleLaunchInvalidAtStepCapacity(#[source] GatedDeltaRuleKernelsError),
    #[error("the delta-rule inputs of a launch list are invalid at the step capacity")]
    DeltaRuleInputsInvalidAtStepCapacity(#[source] GatedDeltaRuleKernelsError),
    #[error(
        "a listed paged attention launch names geometry {geometry_index}, which the round's planned paged attention launches do not hold"
    )]
    PagedAttentionGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a paged attention launch is invalid at the step capacity")]
    PagedAttentionLaunchInvalidAtStepCapacity(#[source] PagedAttentionKernelsError),
    #[error(
        "a listed quantization calibration launch names geometry {geometry_index}, which the round's planned quantization calibration launches do not hold"
    )]
    QuantizationCalibrationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a quantization calibration launch is invalid at the step capacity")]
    QuantizationCalibrationLaunchInvalidAtStepCapacity(
        #[source] QuantizationCalibrationKernelsError,
    ),
    #[error(
        "a listed SwiGLU launch names geometry {geometry_index}, which the round's planned SwiGLU launches do not hold"
    )]
    SwigluGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a SwiGLU launch is invalid at the step capacity")]
    SwigluLaunchInvalidAtStepCapacity(#[source] SwigluKernelsError),
    #[error(
        "a listed normalization launch names geometry {geometry_index}, which the round's planned normalization launches do not hold"
    )]
    NormalizationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a normalization launch is invalid at the step capacity")]
    NormalizationLaunchInvalidAtStepCapacity(#[source] NormalizationKernelsError),
    #[error("an activation quantization is invalid at the step capacity")]
    ActivationQuantizationLaunchInvalidAtStepCapacity(#[source] ActivationQuantizationKernelsError),
    #[error(
        "listed delta-rule input launches name geometry {geometry_index}, which the round's planned launches do not hold"
    )]
    DeltaRuleInputGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("an embedding lookup kernel cannot be launched")]
    EmbeddingLookupKernelNotLaunched(#[source] EmbeddingLookupKernelsError),
    #[error("an activation quantization kernel cannot be launched")]
    ActivationQuantizationKernelNotLaunched(#[source] ActivationQuantizationKernelsError),
    #[error("a dense projection kernel cannot be launched")]
    DenseProjectionKernelNotLaunched(#[source] DenseProjectionKernelsError),
    #[error("a routed-experts kernel cannot be launched")]
    RoutedExpertsKernelNotLaunched(#[source] RoutedExpertsKernelsError),
    #[error("a gated delta rule kernel cannot be launched")]
    GatedDeltaRuleKernelNotLaunched(#[source] GatedDeltaRuleKernelsError),
    #[error("a paged attention kernel cannot be launched")]
    PagedAttentionKernelNotLaunched(#[source] PagedAttentionKernelsError),
    #[error("a quantization calibration kernel cannot be launched")]
    QuantizationCalibrationKernelNotLaunched(#[source] QuantizationCalibrationKernelsError),
    #[error("a SwiGLU kernel cannot be launched")]
    SwigluKernelNotLaunched(#[source] SwigluKernelsError),
    #[error("a normalization kernel cannot be launched")]
    NormalizationKernelNotLaunched(#[source] NormalizationKernelsError),
}
