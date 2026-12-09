use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! paged_attention_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for PagedAttentionKernel {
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
                    dynamic_shared_memory: self.dynamic_shared_memory(),
                }
            }

            fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

paged_attention_kernel_family!([
    AttendHeadsOverBf16KvCells => "attend_heads_over_bf16_kv_cells",
    AttendHeadsOverBf16KvCellsInRowBlockPairs => "attend_heads_over_bf16_kv_cells_in_row_block_pairs",
    AttendHeadsOverFp8E4m3KvCells => "attend_heads_over_fp8_e4m3_kv_cells",
    DeriveRotaryCosinesAndSines => "derive_rotary_cosines_and_sines",
    NormalizeAndRotateAttentionHeads => "normalize_and_rotate_attention_heads",
    SigmoidGateElements => "sigmoid_gate_elements",
    WriteBf16KvCells => "write_bf16_kv_cells",
    WriteFp8E4m3KvCells => "write_fp8_e4m3_kv_cells",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PagedAttentionKernel {
    AttendHeadsOverBf16KvCells,
    AttendHeadsOverBf16KvCellsInRowBlockPairs,
    AttendHeadsOverFp8E4m3KvCells,
    DeriveRotaryCosinesAndSines,
    NormalizeAndRotateAttentionHeads,
    SigmoidGateElements,
    WriteBf16KvCells,
    WriteFp8E4m3KvCells,
}

impl PagedAttentionKernel {
    const fn dynamic_shared_memory(self) -> DynamicSharedMemorySizing {
        match self {
            Self::AttendHeadsOverBf16KvCells
            | Self::AttendHeadsOverBf16KvCellsInRowBlockPairs
            | Self::AttendHeadsOverFp8E4m3KvCells => {
                DynamicSharedMemorySizing::ReadFromModuleSymbol
            }
            Self::DeriveRotaryCosinesAndSines
            | Self::NormalizeAndRotateAttentionHeads
            | Self::SigmoidGateElements
            | Self::WriteBf16KvCells
            | Self::WriteFp8E4m3KvCells => DynamicSharedMemorySizing::Unused,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::PagedAttentionKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            PagedAttentionKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
