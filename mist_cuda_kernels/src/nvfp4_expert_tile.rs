use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4ExpertTile {
    pub mma_warps: c_uint,
    pub rows: c_uint,
    pub warps_with_staging: c_uint,
}
