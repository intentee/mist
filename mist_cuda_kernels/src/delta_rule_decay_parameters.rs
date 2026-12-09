use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleDecayParameters {
    pub decay_rates: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
}

impl WithoutBuffers for DeltaRuleDecayParameters {
    fn without_buffers(self) -> Self {
        Self {
            decay_rates: self.decay_rates.without_buffers(),
            dt_biases: self.dt_biases.without_buffers(),
        }
    }
}
