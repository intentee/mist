use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::cuda_kernels::CudaKernels;

pub struct CudaKernelsAndArena {
    pub kernels: CudaKernels,
    pub arena: CudaDeviceAllocation,
}
