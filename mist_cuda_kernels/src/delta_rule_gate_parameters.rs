use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleGateParameters<'allocations> {
    pub a_logs: &'allocations CudaDeviceRegion,
    pub dt_biases: &'allocations CudaDeviceRegion,
}
