use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;

pub struct CudaKernelsAndArena {
    pub kernels: KernelFamilies,
    pub arena: CudaDeviceAllocation,
}
