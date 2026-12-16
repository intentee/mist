use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::static_bf16_matrix::StaticBf16Matrix;

#[derive(Clone, Copy, Debug)]
pub struct PleLayerWeights {
    pub conv1d: CudaDeviceRegion,
    pub key_value_proj: StaticBf16Matrix,
    pub norm_conv: CudaDeviceRegion,
    pub norm_key: CudaDeviceRegion,
    pub norm_query: CudaDeviceRegion,
}
