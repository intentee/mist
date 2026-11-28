use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_mlp_separate_gate_and_up_weights::CudaMlpSeparateGateAndUpWeights;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaMlpGateAndUpWeights {
    Fused {
        weight: CudaDeviceRegion,
        output_column_count: NonZeroU32,
    },
    Separate(Box<CudaMlpSeparateGateAndUpWeights>),
}
