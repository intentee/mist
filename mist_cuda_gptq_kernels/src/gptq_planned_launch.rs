use std::ffi::c_uint;

use crate::gptq_kernel::GptqKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GptqPlannedLaunch {
    pub kernel: GptqKernel,
    pub block_count: c_uint,
    pub threads_per_block: c_uint,
}
