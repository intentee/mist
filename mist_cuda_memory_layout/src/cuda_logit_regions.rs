use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_lm_head_weight::CudaLmHeadWeight;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaLogitRegions {
    LaidOut {
        lm_head: CudaLmHeadWeight,
        logits: CudaDeviceRegion,
        vocabulary_token_bits: CudaDeviceRegion,
        highest_logits: CudaDeviceRegion,
    },
    NotLaidOut,
}
