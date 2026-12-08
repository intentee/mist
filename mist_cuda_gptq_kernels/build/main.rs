mod gptq_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod gptq_kernel_cubins;

use std::iter;

use crate::gptq_kernel_build_script_error::GptqKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::gptq_kernel_cubins::GptqKernelCubins;

fn main() -> Result<(), GptqKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), GptqKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        GptqKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
