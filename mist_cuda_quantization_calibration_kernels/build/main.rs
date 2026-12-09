mod quantization_calibration_kernel_build_script_error;
#[cfg(target_os = "linux")]
mod quantization_calibration_kernel_cubins;

use std::iter;

use crate::quantization_calibration_kernel_build_script_error::QuantizationCalibrationKernelBuildScriptError;
#[cfg(target_os = "linux")]
use crate::quantization_calibration_kernel_cubins::QuantizationCalibrationKernelCubins;

fn main() -> Result<(), QuantizationCalibrationKernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");

    let kernel_compilations =
        iter::empty::<Result<(), QuantizationCalibrationKernelBuildScriptError>>();
    #[cfg(target_os = "linux")]
    let kernel_compilations = kernel_compilations.chain(iter::once_with(|| {
        QuantizationCalibrationKernelCubins::of_out_dir()
            .and_then(|kernel_cubins| kernel_cubins.compile())
    }));

    kernel_compilations.collect()
}
