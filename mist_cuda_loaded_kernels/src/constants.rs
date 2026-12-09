use std::ffi::CStr;
use std::ffi::c_uint;

/// Threads per warp: `warp_size` = 32 in CUDA 13.2's CCCL `cuda/__device/arch_traits.h`.
pub const THREADS_PER_WARP: c_uint = 32;
/// The device symbol a kernel module sized by its own dynamic shared memory stores that size in, as the kernels that size it define it.
pub(crate) const DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL: &CStr = c"dynamic_shared_memory_bytes";
