use mist_cuda_loaded_kernels::cuda_kernel_image::CudaKernelImage;
use mist_cuda_loaded_kernels::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use mist_cuda_loaded_kernels::loadable_cuda_kernel::LoadableCudaKernel;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelWithDynamicSharedMemoryBytesPastTheDevice {
    SizedPastTheDevice,
}

impl LoadableCudaKernel for KernelWithDynamicSharedMemoryBytesPastTheDevice {
    fn all() -> &'static [Self] {
        &[Self::SizedPastTheDevice]
    }

    fn image(self) -> CudaKernelImage {
        CudaKernelImage {
            cubin: include_bytes!(concat!(
                env!("OUT_DIR"),
                "/dynamic_shared_memory_bytes_past_the_device.cubin"
            )),
            function_name: kernel_function_name!("dynamic_shared_memory_bytes_past_the_device"),
            dynamic_shared_memory: KernelDynamicSharedMemory::SizedByModuleSymbol,
        }
    }

    fn ordinal(self) -> usize {
        0
    }
}
