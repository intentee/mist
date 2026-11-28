use std::ffi::c_uint;

use crate::constants::SPLIT_OUTPUT_SEGMENT_COUNT;

#[repr(C)]
pub struct ProjectionOutputSegmentsParameter {
    pub output_rows: [u64; SPLIT_OUTPUT_SEGMENT_COUNT],
    pub end_columns: [c_uint; SPLIT_OUTPUT_SEGMENT_COUNT],
}
