use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;

#[derive(Clone, Copy, Debug)]
pub struct HyperConnectionWeights {
    pub mix: HyperConnectionMixWeights,
    pub block_inject: CudaDeviceRegion,
}
