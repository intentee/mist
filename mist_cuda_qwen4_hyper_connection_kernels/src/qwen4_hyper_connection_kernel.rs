use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! qwen4_hyper_connection_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for Qwen4HyperConnectionKernel {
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

qwen4_hyper_connection_kernel_family!([
    AddBroadcastToHyperStreams => "qwen4_add_broadcast_to_hyper_streams",
    ExpandHyperStreams => "qwen4_expand_hyper_streams",
    GroupedZeroCenteredRmsNormRows => "qwen4_grouped_rms_norm_rows",
    HyperMixDownSilu => "qwen4_hyper_mix_down_silu",
    HyperStreamInject => "qwen4_hyper_stream_inject",
    HyperStreamMix => "qwen4_hyper_stream_mix",
    HyperStreamMixFromLogits => "qwen4_hyper_stream_mix_from_logits",
    ScaleSiluRows => "qwen4_scale_silu_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4HyperConnectionKernel {
    AddBroadcastToHyperStreams,
    ExpandHyperStreams,
    GroupedZeroCenteredRmsNormRows,
    HyperMixDownSilu,
    HyperStreamInject,
    HyperStreamMix,
    HyperStreamMixFromLogits,
    ScaleSiluRows,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::Qwen4HyperConnectionKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            Qwen4HyperConnectionKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
