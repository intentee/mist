use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetWeightRegions {
    pub query: CudaDeviceRegion,
    pub key: CudaDeviceRegion,
    pub value: CudaDeviceRegion,
    pub output_gate: CudaDeviceRegion,
    pub beta: CudaDeviceRegion,
    pub decay: CudaDeviceRegion,
    pub query_convolution_kernels: CudaDeviceRegion,
    pub key_convolution_kernels: CudaDeviceRegion,
    pub value_convolution_kernels: CudaDeviceRegion,
    pub a_logs: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
    pub norm_scale: CudaDeviceRegion,
    pub output: CudaDeviceRegion,
}
