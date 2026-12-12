use std::ffi::c_uint;

use crate::projection_output_segments_parameter::ProjectionOutputSegmentsParameter;

#[repr(C)]
pub struct RouterAndSplitOutputDestinationParameter {
    pub router_logits: u64,
    pub router_column_count: c_uint,
    pub split_output_segments: ProjectionOutputSegmentsParameter,
}
