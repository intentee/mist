use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernel::ActivationQuantizationKernel;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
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

#[derive(Clone, Copy, Debug)]
pub struct LaunchGeometry<TLaunch> {
    pub launch_without_buffers: TLaunch,
    pub fixed_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression>
    LaunchGeometry<ActivationQuantizationLaunch<TCountExpression>>
{
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<ActivationQuantizationKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<EmbeddingLookupLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<EmbeddingLookupKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<NormalizationLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<NormalizationKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<SwigluLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<SwigluKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression>
    LaunchGeometry<QuantizationCalibrationLaunch<TCountExpression>>
{
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<QuantizationCalibrationKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<PagedAttentionLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<PagedAttentionKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<GatedDeltaRuleLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<GatedDeltaRuleKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<RoutedExpertsLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}

impl<TCountExpression: CountExpression> LaunchGeometry<DenseProjectionLaunch<TCountExpression>> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}
