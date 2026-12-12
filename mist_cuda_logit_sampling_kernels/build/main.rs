mod logit_sampling_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod logit_sampling_kernel_cubins;

use std::iter;

use crate::logit_sampling_kernel_build_script_error::LogitSamplingKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::logit_sampling_kernel_cubins::LogitSamplingKernelCubins;

fn main() -> Result<(), LogitSamplingKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations = iter::empty::<Result<(), LogitSamplingKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        LogitSamplingKernelCubins::of_out_dir().and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
