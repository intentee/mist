use std::ffi::c_int;
use std::ffi::c_uint;

use crate::constants::PROGRAMMATIC_STREAM_SERIALIZATION_LAUNCH_ATTRIBUTE;

#[repr(C, align(8))]
pub struct ProgrammaticStreamSerializationAttribute {
    id: c_uint,
    id_padding: [u8; 4],
    allowed: c_int,
    value_padding: [u8; 60],
}

impl ProgrammaticStreamSerializationAttribute {
    pub(crate) const fn allowed() -> Self {
        Self {
            id: PROGRAMMATIC_STREAM_SERIALIZATION_LAUNCH_ATTRIBUTE,
            id_padding: [0; 4],
            allowed: 1,
            value_padding: [0; 60],
        }
    }
}
