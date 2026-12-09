use std::ffi::CStr;

use crate::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;

#[derive(Clone, Copy, Debug)]
pub struct CudaKernelImage {
    pub cubin: &'static [u8],
    pub function_name: &'static CStr,
    pub dynamic_shared_memory: KernelDynamicSharedMemory,
}
