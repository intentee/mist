use std::ffi::c_uint;

use crate::tensor_map_swizzle::TensorMapSwizzle;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorMapBox {
    pub row_bytes: c_uint,
    pub rows: c_uint,
    pub swizzle: TensorMapSwizzle,
}
