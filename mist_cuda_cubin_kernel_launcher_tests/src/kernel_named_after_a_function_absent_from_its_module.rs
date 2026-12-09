use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelNamedAfterAFunctionAbsentFromItsModule {
    NamedAfterTheTrapFunction,
}

impl CudaKernelFamily for KernelNamedAfterAFunctionAbsentFromItsModule {
    fn all() -> &'static [Self] {
        &[Self::NamedAfterTheTrapFunction]
    }

    fn image(self) -> EmbeddedKernelCubin {
        EmbeddedKernelCubin {
            cubin: include_bytes!(concat!(
                env!("OUT_DIR"),
                "/without_dynamic_shared_memory_bytes.cubin"
            )),
            function_name: kernel_function_name!("trap"),
            dynamic_shared_memory: DynamicSharedMemorySizing::Unused,
        }
    }

    fn ordinal(self) -> usize {
        0
    }
}
