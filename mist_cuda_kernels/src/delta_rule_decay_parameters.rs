use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleDecayParameters {
    pub a_logs: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
}
