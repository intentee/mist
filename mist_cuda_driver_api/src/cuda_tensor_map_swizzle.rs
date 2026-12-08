use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaTensorMapSwizzle {
    Unswizzled,
    Bytes128,
}

impl CudaTensorMapSwizzle {
    /// `CU_TENSOR_MAP_SWIZZLE_NONE` = 0 and `CU_TENSOR_MAP_SWIZZLE_128B` = 3 in CUDA 13.2's `cuda.h`.
    pub(crate) const fn code(self) -> c_uint {
        match self {
            Self::Unswizzled => 0,
            Self::Bytes128 => 3,
        }
    }
}
