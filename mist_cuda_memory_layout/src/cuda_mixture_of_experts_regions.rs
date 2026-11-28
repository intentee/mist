use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::projection_shape::ProjectionShape;

use crate::cuda_nvfp4_expert_weight_regions::CudaNvfp4ExpertWeightRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaMixtureOfExpertsRegions {
    pub router_and_shared_expert_gate: CudaDeviceRegion,
    pub router_and_shared_expert_gate_width: NonZeroU32,
    pub expert_count: NonZeroU32,
    pub experts_per_token: NonZeroU32,
    pub expert_gate_and_up_shape: ProjectionShape,
    pub expert_gate_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_up_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_down_projections: CudaNvfp4ExpertWeightRegions,
    pub shared_expert: CudaSwigluMlpRegions,
}
