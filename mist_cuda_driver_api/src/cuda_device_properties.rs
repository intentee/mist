use std::num::NonZeroU32;
use std::num::NonZeroU64;

use crate::cuda_compute_capability::CudaComputeCapability;
use crate::cuda_version::CudaVersion;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaDeviceProperties {
    pub name: String,
    pub compute_capability: CudaComputeCapability,
    pub total_memory_bytes: usize,
    pub driver_cuda_version: CudaVersion,
    pub multiprocessor_count: NonZeroU32,
    pub memory_bandwidth_bytes_per_second: NonZeroU64,
    pub l2_cache_bytes: u64,
}
