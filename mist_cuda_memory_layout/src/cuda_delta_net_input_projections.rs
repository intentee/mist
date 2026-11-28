use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_delta_net_separate_input_projections::CudaDeltaNetSeparateInputProjections;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaDeltaNetInputProjections {
    Fused { weight: CudaDeviceRegion },
    Separate(Box<CudaDeltaNetSeparateInputProjections>),
}
