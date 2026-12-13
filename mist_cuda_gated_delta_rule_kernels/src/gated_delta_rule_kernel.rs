use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! gated_delta_rule_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for GatedDeltaRuleKernel {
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

gated_delta_rule_kernel_family!([
    CommitConvolutionHistory => "commit_convolution_history",
    ConvolveChannelsAndDeriveTokenGates => "convolve_channels_and_derive_token_gates",
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence => "derive_delta_rule_inputs_of_one_new_token_per_sequence",
    GatedDeltaRuleHeads => "gated_delta_rule_heads",
    GatedDeltaRuleHeadsDeferred => "gated_delta_rule_heads_deferred",
    GatedDeltaRuleHeadsDeferredF16State => "gated_delta_rule_heads_deferred_f16_state",
    GatedDeltaRuleHeadsF16State => "gated_delta_rule_heads_f16_state",
    GatedDeltaRuleHeadsOfOneNewTokenPerSequence => "gated_delta_rule_heads_of_one_new_token_per_sequence",
    GatedDeltaRuleHeadsOfOneNewTokenPerSequenceF16State => "gated_delta_rule_heads_of_one_new_token_per_sequence_f16_state",
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => "normalize_delta_rule_heads_and_derive_chunk_coefficients",
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsDeferred => "normalize_delta_rule_heads_and_derive_chunk_coefficients_deferred",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GatedDeltaRuleKernel {
    CommitConvolutionHistory,
    ConvolveChannelsAndDeriveTokenGates,
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence,
    GatedDeltaRuleHeads,
    GatedDeltaRuleHeadsDeferred,
    GatedDeltaRuleHeadsDeferredF16State,
    GatedDeltaRuleHeadsF16State,
    GatedDeltaRuleHeadsOfOneNewTokenPerSequence,
    GatedDeltaRuleHeadsOfOneNewTokenPerSequenceF16State,
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsDeferred,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::GatedDeltaRuleKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            GatedDeltaRuleKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
