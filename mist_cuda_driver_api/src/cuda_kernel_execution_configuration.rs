use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKernelExecutionConfiguration {
    pub block_count_x: c_uint,
    pub block_count_y: c_uint,
    pub threads_per_block: c_uint,
    pub dynamic_shared_memory_bytes: c_uint,
}
