use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! qwen4_ple_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for Qwen4PleKernel {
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

qwen4_ple_kernel_family!([
    CommitPleConvolutionHistory => "qwen4_ple_commit_conv_history",
    DequantizeFp8NgramRows => "qwen4_dequantize_fp8_ngram_rows",
    DilatedConv1dSiluAdd => "qwen4_ple_dilated_conv1d_silu_add",
    SignedSqrtGate => "qwen4_ple_signed_sqrt_gate",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4PleKernel {
    CommitPleConvolutionHistory,
    DequantizeFp8NgramRows,
    DilatedConv1dSiluAdd,
    SignedSqrtGate,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::Qwen4PleKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            Qwen4PleKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
