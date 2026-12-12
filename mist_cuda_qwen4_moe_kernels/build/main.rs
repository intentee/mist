mod qwen4_moe_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod qwen4_moe_kernel_cubins;

use std::iter;

use crate::qwen4_moe_kernel_build_script_error::Qwen4MoeKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::qwen4_moe_kernel_cubins::Qwen4MoeKernelCubins;

fn main() -> Result<(), Qwen4MoeKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), Qwen4MoeKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        Qwen4MoeKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
