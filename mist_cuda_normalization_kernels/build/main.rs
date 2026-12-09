mod normalization_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod normalization_kernel_cubins;

use std::iter;

use crate::normalization_kernel_build_script_error::NormalizationKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::normalization_kernel_cubins::NormalizationKernelCubins;

fn main() -> Result<(), NormalizationKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), NormalizationKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        NormalizationKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
