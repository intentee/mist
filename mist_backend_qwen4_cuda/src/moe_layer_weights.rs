use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::routed_expert_weights::RoutedExpertWeights;

#[derive(Clone, Copy, Debug)]
pub struct MoeLayerWeights {
    pub router_gate: CudaDeviceRegion,
    pub shared_gate_proj: CudaDeviceRegion,
    pub shared_up_proj: CudaDeviceRegion,
    pub shared_down_proj: CudaDeviceRegion,
    pub shared_expert_gate: CudaDeviceRegion,
    pub routed: RoutedExpertWeights,
}
