mod dense_projection_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod dense_projection_kernel_cubins;

use std::iter;

use crate::dense_projection_kernel_build_script_error::DenseProjectionKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::dense_projection_kernel_cubins::DenseProjectionKernelCubins;

fn main() -> Result<(), DenseProjectionKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), DenseProjectionKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        DenseProjectionKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
