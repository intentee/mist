use mist_cuda_loaded_kernels::cuda_kernel_image::CudaKernelImage;
use mist_cuda_loaded_kernels::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use mist_cuda_loaded_kernels::loadable_cuda_kernel::LoadableCudaKernel;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelNamedAfterAFunctionAbsentFromItsModule {
    NamedAfterTheTrapFunction,
}

impl LoadableCudaKernel for KernelNamedAfterAFunctionAbsentFromItsModule {
    fn all() -> &'static [Self] {
        &[Self::NamedAfterTheTrapFunction]
    }

    fn image(self) -> CudaKernelImage {
        CudaKernelImage {
            cubin: include_bytes!(concat!(
                env!("OUT_DIR"),
                "/without_dynamic_shared_memory_bytes.cubin"
            )),
            function_name: kernel_function_name!("trap"),
            dynamic_shared_memory: KernelDynamicSharedMemory::Unused,
        }
    }

    fn ordinal(self) -> usize {
        0
    }
}
