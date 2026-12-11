use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_delta_net_fp8_e4m3_input_projections::CudaDeltaNetFp8E4m3InputProjections;
use crate::cuda_delta_net_separate_input_projections::CudaDeltaNetSeparateInputProjections;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaDeltaNetInputProjections {
    Bf16Fused { weight: CudaDeviceRegion },
    Fp8E4m3QueryKeyValueAndOutputGateFused(Box<CudaDeltaNetFp8E4m3InputProjections>),
    Separate(Box<CudaDeltaNetSeparateInputProjections>),
}
