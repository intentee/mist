use mist_cuda_loaded_kernels::cuda_kernel_image::CudaKernelImage;
use mist_cuda_loaded_kernels::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use mist_cuda_loaded_kernels::loadable_cuda_kernel::LoadableCudaKernel;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelWithoutDynamicSharedMemoryBytes {
    SizedByAnAbsentSymbol,
}

impl LoadableCudaKernel for KernelWithoutDynamicSharedMemoryBytes {
    fn all() -> &'static [Self] {
        &[Self::SizedByAnAbsentSymbol]
    }

    fn image(self) -> CudaKernelImage {
        CudaKernelImage {
            cubin: include_bytes!(concat!(
                env!("OUT_DIR"),
                "/without_dynamic_shared_memory_bytes.cubin"
            )),
            function_name: kernel_function_name!("without_dynamic_shared_memory_bytes"),
            dynamic_shared_memory: KernelDynamicSharedMemory::SizedByModuleSymbol,
        }
    }

    fn ordinal(self) -> usize {
        0
    }
}
