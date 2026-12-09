mod fixture_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod fixture_kernel_cubins;

use std::iter;

use crate::fixture_kernel_build_script_error::FixtureKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::fixture_kernel_cubins::FixtureKernelCubins;

fn main() -> Result<(), FixtureKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), FixtureKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        FixtureKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
