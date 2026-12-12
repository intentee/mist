use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleDecayParameters {
    pub decay_rates: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
}
