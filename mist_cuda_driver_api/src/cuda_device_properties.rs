use crate::cuda_compute_capability::CudaComputeCapability;
use crate::cuda_version::CudaVersion;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaDeviceProperties {
    pub name: String,
    pub compute_capability: CudaComputeCapability,
    pub total_memory_bytes: usize,
    pub driver_cuda_version: CudaVersion,
}
