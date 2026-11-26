use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetWeightRegions {
    pub query_key_value: CudaProjectionWeights<3>,
    pub output_gate: CudaProjectionWeights<1>,
    pub beta: CudaProjectionWeights<1>,
    pub decay: CudaProjectionWeights<1>,
    pub query_convolution_kernels: CudaDeviceRegion,
    pub key_convolution_kernels: CudaDeviceRegion,
    pub value_convolution_kernels: CudaDeviceRegion,
    pub a_logs: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
    pub norm_scale: CudaDeviceRegion,
    pub output: CudaProjectionWeights<1>,
}
