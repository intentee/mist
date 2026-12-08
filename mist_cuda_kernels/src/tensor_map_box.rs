use std::ffi::c_uint;

use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorMapBox {
    pub row_bytes: c_uint,
    pub rows: c_uint,
    pub swizzle: CudaTensorMapSwizzle,
}
