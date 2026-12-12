use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct HyperConnectionMixWeights {
    pub hc_norm: CudaDeviceRegion,
    pub input_mix_down: CudaDeviceRegion,
    pub input_mix_up: CudaDeviceRegion,
}
