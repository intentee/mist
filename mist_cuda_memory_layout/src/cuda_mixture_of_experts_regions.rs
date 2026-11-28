use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::projection_shape::ProjectionShape;

use crate::cuda_nvfp4_expert_weight_regions::CudaNvfp4ExpertWeightRegions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaMixtureOfExpertsRegions {
    pub router_and_shared_expert_gate: CudaDeviceRegion,
    pub routed_expert_count: NonZeroU32,
    pub routed_experts_per_token: NonZeroU32,
    pub routed_and_shared_expert_count: NonZeroU32,
    pub routed_and_shared_experts_per_token: NonZeroU32,
    pub expert_gate_or_up_shape: ProjectionShape,
    pub expert_gate_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_up_projections: CudaNvfp4ExpertWeightRegions,
    pub expert_down_projections: CudaNvfp4ExpertWeightRegions,
}
