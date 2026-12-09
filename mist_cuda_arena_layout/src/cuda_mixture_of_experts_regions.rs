use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_transformer_decoder_tensor_inventory::expert_projection_widths::ExpertProjectionWidths;

use crate::cuda_nvfp4_expert_input_global_scale_regions::CudaNvfp4ExpertInputGlobalScaleRegions;
use crate::cuda_nvfp4_expert_weight_regions::CudaNvfp4ExpertWeightRegions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaMixtureOfExpertsRegions {
    pub router_and_shared_expert_gate: CudaDeviceRegion,
    pub routed_expert_count: NonZeroU32,
    pub routed_experts_per_token: NonZeroU32,
    pub routed_and_shared_expert_count: NonZeroU32,
    pub routed_and_shared_experts_per_token: NonZeroU32,
    pub expert_widths: ExpertProjectionWidths,
    pub expert_gate_and_up_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_down_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_input_global_scales: CudaNvfp4ExpertInputGlobalScaleRegions,
}
