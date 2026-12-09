mod gated_delta_rule_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod gated_delta_rule_kernel_cubins;

use std::iter;

use crate::gated_delta_rule_kernel_build_script_error::GatedDeltaRuleKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::gated_delta_rule_kernel_cubins::GatedDeltaRuleKernelCubins;

fn main() -> Result<(), GatedDeltaRuleKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), GatedDeltaRuleKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        GatedDeltaRuleKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
