use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernel::ActivationQuantizationKernel;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_recorded_launch::DenseProjectionRecordedLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_gated_delta_rule_kernels::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_normalization_kernels::normalization_kernel::NormalizationKernel;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_paged_attention_kernels::paged_attention_kernel::PagedAttentionKernel;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernel::QuantizationCalibrationKernel;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_routed_experts_kernels::routed_experts_kernel::RoutedExpertsKernel;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_swiglu_kernels::swiglu_kernel::SwigluKernel;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::round_planned_launches::RoundPlannedLaunches;

#[derive(Clone, Debug)]
pub enum KernelLaunchListEntry<TCountExpression: CountExpression> {
    RoutedExperts {
        launch: Box<RoutedExpertsLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    DeltaRuleInputs {
        arguments: Box<DeriveDeltaRuleInputs<TCountExpression>>,
        geometry_index: usize,
    },
    GatedDeltaRule {
        launch: Box<GatedDeltaRuleLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    PagedAttention {
        launch: Box<PagedAttentionLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    QuantizationCalibration {
        launch: Box<QuantizationCalibrationLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    Swiglu {
        launch: Box<SwigluLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    Normalization {
        launch: Box<NormalizationLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    ActivationQuantization {
        launch: Box<ActivationQuantizationLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    EmbeddingLookup {
        launch: Box<EmbeddingLookupLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    DenseProjection {
        launch: DenseProjectionRecordedLaunch<TCountExpression>,
        geometry_index: usize,
    },
}

impl<TCountExpression: CountExpression> KernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &KernelFamilies,
        round_counts: &TCountExpression::RoundCounts,
        RoundPlannedLaunches {
            activation_quantization_launches,
            delta_rule_inputs,
            embedding_lookup_launches,
            normalization_launches,
            swiglu_launches,
            quantization_calibration_launches,
            paged_attention_launches,
            gated_delta_rule_launches,
            routed_experts_launches,
            dense_projection_launches,
        }: &RoundPlannedLaunches,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::DeltaRuleInputs {
                arguments,
                geometry_index,
            } => Self::enqueue_delta_rule_inputs(
                kernels,
                &arguments.resolve(round_counts),
                delta_rule_inputs,
                *geometry_index,
            ),
            Self::ActivationQuantization {
                launch,
                geometry_index,
            } => Self::enqueue_activation_quantization(
                kernels,
                &launch.resolve(round_counts),
                activation_quantization_launches,
                *geometry_index,
                dependent_launch,
            ),
            Self::EmbeddingLookup {
                launch,
                geometry_index,
            } => Self::enqueue_embedding_lookup(
                kernels,
                &launch.resolve(round_counts),
                embedding_lookup_launches,
                *geometry_index,
            ),
            Self::Normalization {
                launch,
                geometry_index,
            } => Self::enqueue_normalization(
                kernels,
                &launch.resolve(round_counts),
                normalization_launches,
                *geometry_index,
                dependent_launch,
            ),
            Self::Swiglu {
                launch,
                geometry_index,
            } => Self::enqueue_swiglu(
                kernels,
                &launch.resolve(round_counts),
                swiglu_launches,
                *geometry_index,
                dependent_launch,
            ),
            Self::QuantizationCalibration {
                launch,
                geometry_index,
            } => Self::enqueue_quantization_calibration(
                kernels,
                &launch.resolve(round_counts),
                quantization_calibration_launches,
                *geometry_index,
            ),
            Self::PagedAttention {
                launch,
                geometry_index,
            } => Self::enqueue_paged_attention(
                kernels,
                &launch.resolve(round_counts),
                paged_attention_launches,
                *geometry_index,
            ),
            Self::GatedDeltaRule {
                launch,
                geometry_index,
            } => Self::enqueue_gated_delta_rule(
                kernels,
                &launch.resolve(round_counts),
                gated_delta_rule_launches,
                *geometry_index,
            ),
            Self::RoutedExperts {
                launch,
                geometry_index,
            } => Self::enqueue_routed_experts(
                kernels,
                &launch.resolve(round_counts),
                routed_experts_launches,
                *geometry_index,
            ),
            Self::DenseProjection {
                launch,
                geometry_index,
            } => Self::enqueue_dense_projection(
                kernels,
                launch,
                round_counts,
                dense_projection_launches,
                *geometry_index,
            ),
        }
    }

    fn enqueue_activation_quantization(
        kernels: &KernelFamilies,
        launch: &ActivationQuantizationLaunch,
        activation_quantization_launches: &[PlannedKernelLaunch<ActivationQuantizationKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        activation_quantization_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::ActivationQuantizationGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .activation_quantization()
                    .launch(kernels.device(), launch, planned, dependent_launch)
                    .map_err(CudaKernelsError::ActivationQuantizationKernelNotLaunched)
            })
    }

    fn enqueue_delta_rule_inputs(
        kernels: &KernelFamilies,
        arguments: &DeriveDeltaRuleInputs,
        delta_rule_inputs: &[DeltaRuleInputPlannedLaunches],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        delta_rule_inputs
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::DeltaRuleInputGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned_launches| {
                kernels
                    .gated_delta_rule()
                    .launch_delta_rule_inputs(kernels.device(), arguments, planned_launches)
                    .map_err(CudaKernelsError::GatedDeltaRuleKernelNotLaunched)
            })
    }

    fn enqueue_dense_projection(
        kernels: &KernelFamilies,
        launch: &DenseProjectionRecordedLaunch<TCountExpression>,
        round_counts: &TCountExpression::RoundCounts,
        dense_projection_launches: &[PlannedKernelLaunch<DenseProjectionKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        dense_projection_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::DenseProjectionGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .dense_projection()
                    .launch_recorded(kernels.device(), launch, round_counts, planned)
                    .map_err(CudaKernelsError::DenseProjectionKernelNotLaunched)
            })
    }

    fn enqueue_embedding_lookup(
        kernels: &KernelFamilies,
        launch: &EmbeddingLookupLaunch,
        embedding_lookup_launches: &[PlannedKernelLaunch<EmbeddingLookupKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        embedding_lookup_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::EmbeddingLookupGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .embedding_lookup()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::EmbeddingLookupKernelNotLaunched)
            })
    }

    fn enqueue_gated_delta_rule(
        kernels: &KernelFamilies,
        launch: &GatedDeltaRuleLaunch,
        gated_delta_rule_launches: &[PlannedKernelLaunch<GatedDeltaRuleKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        gated_delta_rule_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::GatedDeltaRuleGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .gated_delta_rule()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::GatedDeltaRuleKernelNotLaunched)
            })
    }

    fn enqueue_normalization(
        kernels: &KernelFamilies,
        launch: &NormalizationLaunch,
        normalization_launches: &[PlannedKernelLaunch<NormalizationKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        normalization_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::NormalizationGeometryNotInRoundPlannedLaunches { geometry_index },
            )
            .and_then(|planned| {
                kernels
                    .normalization()
                    .launch(kernels.device(), launch, planned, dependent_launch)
                    .map_err(CudaKernelsError::NormalizationKernelNotLaunched)
            })
    }

    fn enqueue_paged_attention(
        kernels: &KernelFamilies,
        launch: &PagedAttentionLaunch,
        paged_attention_launches: &[PlannedKernelLaunch<PagedAttentionKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        paged_attention_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::PagedAttentionGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .paged_attention()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::PagedAttentionKernelNotLaunched)
            })
    }

    fn enqueue_quantization_calibration(
        kernels: &KernelFamilies,
        launch: &QuantizationCalibrationLaunch,
        quantization_calibration_launches: &[PlannedKernelLaunch<QuantizationCalibrationKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        quantization_calibration_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::QuantizationCalibrationGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .quantization_calibration()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::QuantizationCalibrationKernelNotLaunched)
            })
    }

    fn enqueue_routed_experts(
        kernels: &KernelFamilies,
        launch: &RoutedExpertsLaunch,
        routed_experts_launches: &[PlannedKernelLaunch<RoutedExpertsKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        routed_experts_launches
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::RoutedExpertsGeometryNotInRoundPlannedLaunches { geometry_index },
            )
            .and_then(|planned| {
                kernels
                    .routed_experts()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::RoutedExpertsKernelNotLaunched)
            })
    }

    fn enqueue_swiglu(
        kernels: &KernelFamilies,
        launch: &SwigluLaunch,
        swiglu_launches: &[PlannedKernelLaunch<SwigluKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        swiglu_launches
            .get(geometry_index)
            .copied()
            .ok_or(CudaKernelsError::SwigluGeometryNotInRoundPlannedLaunches { geometry_index })
            .and_then(|planned| {
                kernels
                    .swiglu()
                    .launch(kernels.device(), launch, planned, dependent_launch)
                    .map_err(CudaKernelsError::SwigluKernelNotLaunched)
            })
    }
}
