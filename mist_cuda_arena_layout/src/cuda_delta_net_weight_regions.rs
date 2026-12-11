use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_delta_net_input_projections::CudaDeltaNetInputProjections;
use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetWeightRegions {
    pub input_projections: CudaDeltaNetInputProjections,
    pub convolution_weights: CudaDeviceRegion,
    pub decay_rates: CudaDeviceRegion,
    pub dt_biases: CudaDeviceRegion,
    pub norm_scale: CudaDeviceRegion,
    pub output: CudaProjectionWeights<1>,
}
