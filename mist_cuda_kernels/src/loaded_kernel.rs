use std::ffi::c_uint;

use mist_cuda_driver_api::cuda_function::CudaFunction;
use mist_cuda_driver_api::cuda_module::CudaModule;

use crate::cuda_kernel::CudaKernel;

#[derive(Debug)]
pub struct LoadedKernel {
    pub kernel: CudaKernel,
    pub module: CudaModule,
    pub function: CudaFunction,
    pub dynamic_shared_memory_bytes: c_uint,
}
