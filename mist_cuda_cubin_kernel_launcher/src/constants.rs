#[cfg(feature = "cuda")]
use std::ffi::CStr;
use std::ffi::c_uint;

/// Major version of the CUDA toolkit every kernel cubin is compiled with, CUDA 13.2, which `headers/pinned_toolchain.cuh` of `mist_cuda_build` asserts nvcc is; a driver must support it to load the cubins.
pub const CUBIN_CUDA_MAJOR_VERSION: u16 = 13;
/// Minor version of that toolkit, CUDA 13.2.
pub const CUBIN_CUDA_MINOR_VERSION: u16 = 2;
/// The most thread blocks along grid y: `max_grid_dim_y` = 64 × 1024 − 1 of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `__common_arch_traits`).
pub const MAX_GRID_BLOCK_COUNT_Y: c_uint = 65_535;
/// The most threads of one thread block: `max_threads_per_block` = 1024 of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `__common_arch_traits`).
pub const MAX_THREADS_PER_BLOCK: c_uint = 1_024;
/// Shared memory the driver reserves for each block: `reserved_shared_memory_per_block` = 1,024 of the same traits for compute capability 8.0 and later (`__common_arch_traits`), as the RTX 5090 reports.
pub const RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK: c_uint = 1_024;
/// Shared memory of one multiprocessor: `max_shared_memory_per_multiprocessor` = 100 KiB of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `arch_traits<arch_id::sm_120>`), as the RTX 5090 reports.
pub const SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR: c_uint = 102_400;
/// Threads per warp: `warp_size` = 32 in CUDA 13.2's CCCL `cuda/__device/arch_traits.h`.
pub const THREADS_PER_WARP: c_uint = 32;
/// Warp schedulers per multiprocessor: each SM has four sub partitions with a warp scheduler each (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Streaming Multiprocessor").
pub const WARP_SCHEDULERS_PER_MULTIPROCESSOR: c_uint = 4;
/// The device symbol a kernel module sized by its own dynamic shared memory stores that size in, as the kernels that size it define it.
#[cfg(feature = "cuda")]
pub(crate) const DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL: &CStr = c"dynamic_shared_memory_bytes";
