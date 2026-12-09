use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! embedding_lookup_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for EmbeddingLookupKernel {
            fn all() -> &'static [Self] {
                &[$(Self::$variant,)*]
            }

            fn image(self) -> EmbeddedKernelCubin {
                EmbeddedKernelCubin {
                    cubin: match self {
                        $(Self::$variant => {
                            include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                        })*
                    },
                    function_name: match self {
                        $(Self::$variant => kernel_function_name!($kernel_name),)*
                    },
                    dynamic_shared_memory: DynamicSharedMemorySizing::Unused,
                }
            }

            fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

embedding_lookup_kernel_family!([
    GatherEmbeddingRows => "gather_embedding_rows",
    GatherF32EmbeddingRows => "gather_f32_embedding_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingLookupKernel {
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::EmbeddingLookupKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            EmbeddingLookupKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
