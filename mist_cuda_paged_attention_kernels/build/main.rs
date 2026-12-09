mod paged_attention_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod paged_attention_kernel_cubins;

use std::iter;

use crate::paged_attention_kernel_build_script_error::PagedAttentionKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::paged_attention_kernel_cubins::PagedAttentionKernelCubins;

fn main() -> Result<(), PagedAttentionKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), PagedAttentionKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        PagedAttentionKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
