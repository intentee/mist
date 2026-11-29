mod kernel_build_script_error;
#[cfg(target_os = "linux")]
mod kernel_cubins;

use std::iter;

use crate::kernel_build_script_error::KernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::kernel_cubins::KernelCubins;

fn main() -> Result<(), KernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");
    println!("cargo::rerun-if-changed=kernels");
    println!("cargo::rerun-if-changed=../vendor/cutlass/include");

    let kernel_compilations = iter::empty::<Result<(), KernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        KernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
