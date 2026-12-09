mod activation_quantization_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod activation_quantization_kernel_cubins;

use std::iter;

use crate::activation_quantization_kernel_build_script_error::ActivationQuantizationKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::activation_quantization_kernel_cubins::ActivationQuantizationKernelCubins;

fn main() -> Result<(), ActivationQuantizationKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations =
        iter::empty::<Result<(), ActivationQuantizationKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        ActivationQuantizationKernelCubins::of_out_dir()
            .and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
