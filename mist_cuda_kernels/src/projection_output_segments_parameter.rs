use std::ffi::c_uint;

use crate::constants::PROJECTION_OUTPUT_SEGMENT_COUNT;

#[repr(C)]
pub struct ProjectionOutputSegmentsParameter {
    pub rows: [u64; PROJECTION_OUTPUT_SEGMENT_COUNT],
    pub end_columns: [c_uint; PROJECTION_OUTPUT_SEGMENT_COUNT],
}
