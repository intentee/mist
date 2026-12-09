use mist_cuda_activation_quantization_kernels::activation_quantization_kernel::ActivationQuantizationKernel;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_gated_delta_rule_kernels::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use mist_cuda_normalization_kernels::normalization_kernel::NormalizationKernel;
use mist_cuda_paged_attention_kernels::paged_attention_kernel::PagedAttentionKernel;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernel::QuantizationCalibrationKernel;
use mist_cuda_routed_experts_kernels::routed_experts_kernel::RoutedExpertsKernel;
use mist_cuda_swiglu_kernels::swiglu_kernel::SwigluKernel;

#[derive(Clone, Debug)]
pub struct RoundPlannedLaunches {
    pub activation_quantization_launches: Vec<PlannedKernelLaunch<ActivationQuantizationKernel>>,
    pub delta_rule_inputs: Vec<DeltaRuleInputPlannedLaunches>,
    pub embedding_lookup_launches: Vec<PlannedKernelLaunch<EmbeddingLookupKernel>>,
    pub normalization_launches: Vec<PlannedKernelLaunch<NormalizationKernel>>,
    pub swiglu_launches: Vec<PlannedKernelLaunch<SwigluKernel>>,
    pub quantization_calibration_launches: Vec<PlannedKernelLaunch<QuantizationCalibrationKernel>>,
    pub paged_attention_launches: Vec<PlannedKernelLaunch<PagedAttentionKernel>>,
    pub gated_delta_rule_launches: Vec<PlannedKernelLaunch<GatedDeltaRuleKernel>>,
    pub routed_experts_launches: Vec<PlannedKernelLaunch<RoutedExpertsKernel>>,
    pub dense_projection_launches: Vec<PlannedKernelLaunch<DenseProjectionKernel>>,
}
