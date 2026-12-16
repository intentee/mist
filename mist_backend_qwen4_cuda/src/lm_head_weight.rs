use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::dfloat11_lm_head_slice::Dfloat11LmHeadSlice;

#[derive(Clone, Debug)]
pub enum LmHeadWeight {
    Uncompressed(CudaDeviceRegion),
    Dfloat11Sliced(Vec<Dfloat11LmHeadSlice>),
}
