use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::routed_expert_weights::RoutedExpertWeights;
use crate::static_bf16_matrix::StaticBf16Matrix;

#[derive(Clone, Copy, Debug)]
pub struct MoeLayerWeights {
    pub router_and_shared_gate_up_proj: StaticBf16Matrix,
    pub shared_expert_down_proj: StaticBf16Matrix,
    pub shared_expert_gate: CudaDeviceRegion,
    pub routed: RoutedExpertWeights,
}
