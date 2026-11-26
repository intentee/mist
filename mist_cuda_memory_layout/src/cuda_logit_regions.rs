use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_lm_head_rows::CudaLmHeadRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaLogitRegions {
    LaidOut {
        lm_head: CudaLmHeadRows,
        logits: CudaDeviceRegion,
    },
    NotLaidOut,
}
