mod dfloat11_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod dfloat11_kernel_cubins;

use std::iter;

use crate::dfloat11_kernel_build_script_error::Dfloat11KernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::dfloat11_kernel_cubins::Dfloat11KernelCubins;

fn main() -> Result<(), Dfloat11KernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), Dfloat11KernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        Dfloat11KernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
