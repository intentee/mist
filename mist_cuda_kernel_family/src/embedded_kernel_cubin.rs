use std::ffi::CStr;

use crate::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;

#[derive(Clone, Copy, Debug)]
pub struct EmbeddedKernelCubin {
    pub cubin: &'static [u8],
    pub function_name: &'static CStr,
    pub dynamic_shared_memory: DynamicSharedMemorySizing,
}
