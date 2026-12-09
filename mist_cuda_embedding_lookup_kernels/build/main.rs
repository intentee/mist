mod embedding_lookup_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod embedding_lookup_kernel_cubins;

use std::iter;

use crate::embedding_lookup_kernel_build_script_error::EmbeddingLookupKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::embedding_lookup_kernel_cubins::EmbeddingLookupKernelCubins;

fn main() -> Result<(), EmbeddingLookupKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), EmbeddingLookupKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        EmbeddingLookupKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
