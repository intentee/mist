use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_nvfp4_input_regions::CudaNvfp4InputRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaMixtureOfExpertsWorkspaceRegions {
    pub router_and_shared_expert_gate_logits: CudaDeviceRegion,
    pub token_experts: CudaDeviceRegion,
    pub token_expert_routing_weights: CudaDeviceRegion,
    pub grouped_row_token_indices: CudaDeviceRegion,
    pub assignment_grouped_row_indices: CudaDeviceRegion,
    pub tile_experts: CudaDeviceRegion,
    pub tile_first_rows: CudaDeviceRegion,
    pub tile_row_counts: CudaDeviceRegion,
    pub tile_count: CudaDeviceRegion,
    pub expert_gate_and_up_outputs: CudaDeviceRegion,
    pub expert_swiglu_outputs: CudaDeviceRegion,
    pub expert_down_inputs: CudaNvfp4InputRegions,
    pub expert_outputs: CudaDeviceRegion,
}
