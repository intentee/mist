use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernel::ActivationQuantizationKernel;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_normalization_kernels::normalization_kernel::NormalizationKernel;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_paged_attention_kernels::paged_attention_kernel::PagedAttentionKernel;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernel::QuantizationCalibrationKernel;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_swiglu_kernels::swiglu_kernel::SwigluKernel;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;

use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::round_planned_launches::RoundPlannedLaunches;
use crate::unsplit_kernel_launch_list_entry::UnsplitKernelLaunchListEntry;

#[derive(Clone, Debug)]
pub enum KernelLaunchListEntry<TCountExpression: CountExpression> {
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
