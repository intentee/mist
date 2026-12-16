use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::qwen4_sparse_attention_kernel_build_script_error::Qwen4SparseAttentionKernelBuildScriptError;

const KERNEL_NAMES: [&str; 10] = [
    "qwen4_qsa_attend_kv_ring_and_gate",
    "qwen4_qsa_commit_tail_history",
    "qwen4_qsa_compress_index_keys",
    "qwen4_qsa_prep_qkv_and_write_kv_pages",
    "qwen4_qsa_prep_qkv_and_write_kv_ring",
    "qwen4_qsa_prepare_index_queries",
    "qwen4_qsa_score_and_select_groups",
    "qwen4_qsa_sparse_attend_and_gate",
    "qwen4_qsa_sparse_attend_gqa8_split_k",
    "qwen4_qsa_sparse_attend_split_k_reduce",
];

pub struct Qwen4SparseAttentionKernelCubins {
    out_dir: PathBuf,
}

impl Qwen4SparseAttentionKernelCubins {
    pub fn of_out_dir() -> Result<Self, Qwen4SparseAttentionKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Qwen4SparseAttentionKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Qwen4SparseAttentionKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Qwen4SparseAttentionKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
