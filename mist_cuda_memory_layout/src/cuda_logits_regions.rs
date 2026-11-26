use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_lm_head_region::CudaLmHeadRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaLogitsRegions {
    Served {
        lm_head: CudaLmHeadRegion,
        logits: CudaDeviceRegion,
    },
    NotServed,
}
