use std::ffi::c_uint;
use std::ffi::c_void;

use crate::programmatic_stream_serialization_attribute::ProgrammaticStreamSerializationAttribute;

#[repr(C)]
pub struct CuLaunchConfig {
    pub grid_dimension_x: c_uint,
    pub grid_dimension_y: c_uint,
    pub grid_dimension_z: c_uint,
    pub block_dimension_x: c_uint,
    pub block_dimension_y: c_uint,
    pub block_dimension_z: c_uint,
    pub shared_memory_bytes: c_uint,
    pub stream: *mut c_void,
    pub attributes: *mut ProgrammaticStreamSerializationAttribute,
    pub attribute_count: c_uint,
}
