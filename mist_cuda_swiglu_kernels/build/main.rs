mod swiglu_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod swiglu_kernel_cubins;

use std::iter;

use crate::swiglu_kernel_build_script_error::SwigluKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::swiglu_kernel_cubins::SwigluKernelCubins;

fn main() -> Result<(), SwigluKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), SwigluKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        SwigluKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
