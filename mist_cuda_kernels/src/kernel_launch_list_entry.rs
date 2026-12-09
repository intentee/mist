use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernel::ActivationQuantizationKernel;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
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

use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::round_planned_launches::RoundPlannedLaunches;
use crate::unsplit_kernel_launch_list_entry::UnsplitKernelLaunchListEntry;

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
    Unsplit(UnsplitKernelLaunchListEntry<TCountExpression>),
}

impl<TCountExpression: CountExpression> KernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        round_counts: &TCountExpression::RoundCounts,
        round_planned_launches: &RoundPlannedLaunches,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::DeltaRuleInputs {
                arguments,
                geometry_index,
            } => round_planned_launches
                .delta_rule_inputs
                .get(*geometry_index)
                .copied()
                .ok_or(
                    CudaKernelsError::DeltaRuleInputGeometryNotInRoundPlannedLaunches {
                        geometry_index: *geometry_index,
                    },
                )
                .and_then(|planned_launches| {
                    kernels
                        .gated_delta_rule()
                        .launch_delta_rule_inputs(
                            kernels.device(),
                            &arguments.resolve(round_counts),
                            planned_launches,
                        )
                        .map_err(CudaKernelsError::GatedDeltaRuleKernelNotLaunched)
                }),
            Self::ActivationQuantization {
                launch,
                geometry_index,
            } => Self::enqueue_activation_quantization(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.activation_quantizations,
                *geometry_index,
                dependent_launch,
            ),
            Self::EmbeddingLookup {
                launch,
                geometry_index,
            } => Self::enqueue_embedding_lookup(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.embedding_lookups,
                *geometry_index,
            ),
            Self::Normalization {
                launch,
                geometry_index,
            } => Self::enqueue_normalization(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.normalizations,
                *geometry_index,
                dependent_launch,
            ),
            Self::Swiglu {
                launch,
                geometry_index,
            } => Self::enqueue_swiglu(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.swiglus,
                *geometry_index,
                dependent_launch,
            ),
            Self::QuantizationCalibration {
                launch,
                geometry_index,
            } => Self::enqueue_quantization_calibration(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.quantization_calibrations,
                *geometry_index,
            ),
            Self::PagedAttention {
                launch,
                geometry_index,
            } => Self::enqueue_paged_attention(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.paged_attentions,
                *geometry_index,
            ),
            Self::GatedDeltaRule {
                launch,
                geometry_index,
            } => Self::enqueue_gated_delta_rule(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.gated_delta_rules,
                *geometry_index,
            ),
            Self::RoutedExperts {
                launch,
                geometry_index,
            } => Self::enqueue_routed_experts(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.routed_expertss,
                *geometry_index,
            ),
            Self::Unsplit(entry) => entry.enqueue(kernels, round_counts, round_planned_launches),
        }
    }

    fn enqueue_activation_quantization(
        kernels: &CudaKernels,
        launch: &ActivationQuantizationLaunch,
        activation_quantizations: &[PlannedKernelLaunch<ActivationQuantizationKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        activation_quantizations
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

    fn enqueue_embedding_lookup(
        kernels: &CudaKernels,
        launch: &EmbeddingLookupLaunch,
        embedding_lookups: &[PlannedKernelLaunch<EmbeddingLookupKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        embedding_lookups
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
        kernels: &CudaKernels,
        launch: &GatedDeltaRuleLaunch,
        gated_delta_rules: &[PlannedKernelLaunch<GatedDeltaRuleKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        gated_delta_rules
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
        kernels: &CudaKernels,
        launch: &NormalizationLaunch,
        normalizations: &[PlannedKernelLaunch<NormalizationKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        normalizations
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
        kernels: &CudaKernels,
        launch: &PagedAttentionLaunch,
        paged_attentions: &[PlannedKernelLaunch<PagedAttentionKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        paged_attentions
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
        kernels: &CudaKernels,
        launch: &QuantizationCalibrationLaunch,
        quantization_calibrations: &[PlannedKernelLaunch<QuantizationCalibrationKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        quantization_calibrations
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
        kernels: &CudaKernels,
        launch: &RoutedExpertsLaunch,
        routed_expertss: &[PlannedKernelLaunch<RoutedExpertsKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        routed_expertss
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
        kernels: &CudaKernels,
        launch: &SwigluLaunch,
        swiglus: &[PlannedKernelLaunch<SwigluKernel>],
        geometry_index: usize,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        swiglus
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
