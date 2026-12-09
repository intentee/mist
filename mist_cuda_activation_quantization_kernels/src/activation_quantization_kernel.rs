use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! activation_quantization_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for ActivationQuantizationKernel {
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

activation_quantization_kernel_family!([
    QuantizeFp8E4m3TokenRows => "quantize_fp8_e4m3_token_rows",
    QuantizeNvfp4TokenRows => "quantize_nvfp4_token_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationQuantizationKernel {
    QuantizeFp8E4m3TokenRows,
    QuantizeNvfp4TokenRows,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::ActivationQuantizationKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            ActivationQuantizationKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
