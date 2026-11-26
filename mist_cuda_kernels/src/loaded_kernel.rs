use std::ffi::c_void;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_error_variants::KernelErrorVariants;

#[derive(Debug)]
pub struct LoadedKernel {
    pub kernel: CudaKernel,
    pub module: *mut c_void,
    pub function: *mut c_void,
    pub error_variants: KernelErrorVariants,
}

unsafe impl Send for LoadedKernel {}

unsafe impl Sync for LoadedKernel {}
