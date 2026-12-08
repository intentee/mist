use std::ffi::c_int;
use std::ffi::c_uint;

/// `CUlaunchAttribute` of `cuda.h` in CUDA 13.2 (lines 2375 and 2471–2475): a 4-byte attribute id padded to 8 bytes, then a 64-byte value union whose first 4 bytes hold `programmaticStreamSerializationAllowed`.
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` = 6 in CUDA 13.2's `cuda.h`.
const PROGRAMMATIC_STREAM_SERIALIZATION_ATTRIBUTE_ID: c_uint = 6;

#[repr(C, align(8))]
pub struct ProgrammaticStreamSerializationAttribute {
    id: c_uint,
    id_padding: [u8; 4],
    allowed: c_int,
    value_padding: [u8; 60],
}

impl ProgrammaticStreamSerializationAttribute {
    pub const fn allowed() -> Self {
        Self {
            id: PROGRAMMATIC_STREAM_SERIALIZATION_ATTRIBUTE_ID,
            id_padding: [0; 4],
            allowed: 1,
            value_padding: [0; 60],
        }
    }
}
