use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MmaRowGridTile {
    pub rows: c_uint,
    pub columns: c_uint,
    pub warps: c_uint,
}
