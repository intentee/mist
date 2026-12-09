mod routed_experts_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod routed_experts_kernel_cubins;

use std::iter;

use crate::routed_experts_kernel_build_script_error::RoutedExpertsKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::routed_experts_kernel_cubins::RoutedExpertsKernelCubins;

fn main() -> Result<(), RoutedExpertsKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), RoutedExpertsKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        RoutedExpertsKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
