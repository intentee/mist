use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! qwen4_sparse_attention_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for Qwen4SparseAttentionKernel {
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

qwen4_sparse_attention_kernel_family!([
    AttendKvRingAndGate => "qwen4_qsa_attend_kv_ring_and_gate",
    CommitQsaTailHistory => "qwen4_qsa_commit_tail_history",
    CompressIndexKeys => "qwen4_qsa_compress_index_keys",
    PrepareIndexQueries => "qwen4_qsa_prepare_index_queries",
    PrepareQkvAndWriteKvPages => "qwen4_qsa_prep_qkv_and_write_kv_pages",
    PrepareQkvAndWriteKvRing => "qwen4_qsa_prep_qkv_and_write_kv_ring",
    ScoreAndSelectKeyBlocks => "qwen4_qsa_score_and_select_groups",
    SparseAttendAndGate => "qwen4_qsa_sparse_attend_and_gate",
    SparseAttendGqa8SplitK => "qwen4_qsa_sparse_attend_gqa8_split_k",
    SparseAttendSplitKReduce => "qwen4_qsa_sparse_attend_split_k_reduce",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4SparseAttentionKernel {
    AttendKvRingAndGate,
    CommitQsaTailHistory,
    CompressIndexKeys,
    PrepareIndexQueries,
    PrepareQkvAndWriteKvPages,
    PrepareQkvAndWriteKvRing,
    ScoreAndSelectKeyBlocks,
    SparseAttendAndGate,
    SparseAttendGqa8SplitK,
    SparseAttendSplitKReduce,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::Qwen4SparseAttentionKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            Qwen4SparseAttentionKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
