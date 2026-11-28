use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_delta_net_input_projections::CudaDeltaNetInputProjections;
use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetWeightRegions {
    pub input_projections: CudaDeltaNetInputProjections,
    pub query_convolution_kernels: CudaDeviceRegion,
    pub key_convolution_kernels: CudaDeviceRegion,
    pub value_convolution_kernels: CudaDeviceRegion,
    pub a_logs: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
    pub norm_scale: CudaDeviceRegion,
    pub output: CudaProjectionWeights<1>,
}
