use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! qwen4_moe_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for Qwen4MoeKernel {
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

qwen4_moe_kernel_family!([
    AddGatedSharedExpert => "qwen4_add_gated_shared_expert",
    Bf16ExpertLinearGatheringRows => "qwen4_bf16_expert_linear_gathering_rows",
    Bf16ExpertLinearGroupedRows => "qwen4_bf16_expert_linear_grouped_rows",
    RouteTokens => "qwen4_route_tokens",
]);

/// Compiled Qwen4 mixture-of-experts CUDA kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4MoeKernel {
    AddGatedSharedExpert,
    Bf16ExpertLinearGatheringRows,
    Bf16ExpertLinearGroupedRows,
    RouteTokens,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::Qwen4MoeKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            Qwen4MoeKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
