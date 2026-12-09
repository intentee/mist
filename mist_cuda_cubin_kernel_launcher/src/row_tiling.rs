use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowTiling {
    Available { column_block_count: c_uint },
    Unavailable,
}
