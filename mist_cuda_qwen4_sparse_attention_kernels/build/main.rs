mod qwen4_sparse_attention_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod qwen4_sparse_attention_kernel_cubins;

use std::iter;

use crate::qwen4_sparse_attention_kernel_build_script_error::Qwen4SparseAttentionKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::qwen4_sparse_attention_kernel_cubins::Qwen4SparseAttentionKernelCubins;

fn main() -> Result<(), Qwen4SparseAttentionKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations =
        iter::empty::<Result<(), Qwen4SparseAttentionKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        Qwen4SparseAttentionKernelCubins::of_out_dir()
            .and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
