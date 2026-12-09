use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::counts::Counts;
use mist_batch_dimension_expressions::round_counts::RoundCounts;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_gated_delta_rule_kernels::delta_rule_input_geometry::DeltaRuleInputGeometry;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch_list_entry::KernelLaunchListEntry;
use crate::launch_geometry::LaunchGeometry;
use crate::round_planned_launches::RoundPlannedLaunches;

#[derive(Clone, Debug)]
pub struct KernelLaunchList<TCountExpression: CountExpression> {
    pub(crate) step_capacity: TCountExpression::Counts,
    pub(crate) activation_quantization_geometries:
        Vec<LaunchGeometry<ActivationQuantizationLaunch<TCountExpression>>>,
    pub(crate) delta_rule_input_geometries: Vec<DeltaRuleInputGeometry<TCountExpression>>,
    pub(crate) embedding_lookup_geometries:
        Vec<LaunchGeometry<EmbeddingLookupLaunch<TCountExpression>>>,
    pub(crate) normalization_geometries: Vec<LaunchGeometry<NormalizationLaunch<TCountExpression>>>,
    pub(crate) swiglu_geometries: Vec<LaunchGeometry<SwigluLaunch<TCountExpression>>>,
    pub(crate) quantization_calibration_geometries:
        Vec<LaunchGeometry<QuantizationCalibrationLaunch<TCountExpression>>>,
    pub(crate) paged_attention_geometries:
        Vec<LaunchGeometry<PagedAttentionLaunch<TCountExpression>>>,
    pub(crate) gated_delta_rule_geometries:
        Vec<LaunchGeometry<GatedDeltaRuleLaunch<TCountExpression>>>,
    pub(crate) routed_experts_geometries:
        Vec<LaunchGeometry<RoutedExpertsLaunch<TCountExpression>>>,
    pub(crate) dense_projection_geometries:
        Vec<LaunchGeometry<DenseProjectionLaunch<TCountExpression>>>,
    pub(crate) launches: Vec<KernelLaunchListEntry<TCountExpression>>,
}

impl<TCountExpression: CountExpression> KernelLaunchList<TCountExpression> {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the step capacity the list was validated at, of a listed launch whose planned launch the round does not hold, of a context that cannot be made current, or of a kernel that cannot be launched. The launches are only queued: [`KernelFamilies::await_queued_kernels`] waits for them.
    pub fn enqueue_all(
        &self,
        kernels: &KernelFamilies,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        counts
            .ensure_within(self.step_capacity)
            .map_err(CudaKernelsError::RoundCountsAboveStepCapacity)
            .and_then(|()| {
                let round_counts = TCountExpression::RoundCounts::of_counts(counts);
                let round_planned_launches = RoundPlannedLaunches {
                    activation_quantization_launches: self
                        .activation_quantization_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    delta_rule_inputs: self
                        .delta_rule_input_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launches(&round_counts))
                        .collect(),
                    embedding_lookup_launches: self
                        .embedding_lookup_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    normalization_launches: self
                        .normalization_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    swiglu_launches: self
                        .swiglu_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    quantization_calibration_launches: self
                        .quantization_calibration_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    paged_attention_launches: self
                        .paged_attention_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    gated_delta_rule_launches: self
                        .gated_delta_rule_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    routed_experts_launches: self
                        .routed_experts_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                    dense_projection_launches: self
                        .dense_projection_geometries
                        .iter()
                        .map(|geometry| geometry.round_planned_launch(&round_counts))
                        .collect(),
                };

                let dependent_launch = round_counts.dependent_launch();

                self.launches.iter().try_for_each(|listed_launch| {
                    listed_launch.enqueue(
                        kernels,
                        &round_counts,
                        &round_planned_launches,
                        dependent_launch,
                    )
                })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the step capacity the list was validated at, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn launch_all_and_await(
        &self,
        kernels: &KernelFamilies,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        self.enqueue_all(kernels, counts).and_then(|()| {
            kernels
                .await_queued_kernels()
                .map_err(CudaKernelsError::QueuedLaunchesNotCompleted)
        })
    }
}
