use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::macro_definition::MacroDefinition;

use crate::normalization_kernel_build_script_error::NormalizationKernelBuildScriptError;

const KERNEL_NAMES: [&str; 5] = [
    "add_rms_norm_and_quantize_fp8_e4m3_rows",
    "add_rms_norm_and_quantize_nvfp4_rows",
    "add_rms_norm_rows",
    "gated_rms_norm_rows",
    "rms_norm_rows",
];
/// Maximum 16-byte vectors of 8 BF16 columns per thread in `rms_norm_vectors.cuh` (Qwen4-35B-A3B `hidden_size` 2,048 is 256 vectors, well within `MAX_THREADS_PER_BLOCK` = 1,024).
const RMS_NORM_MAX_VECTORS_PER_THREAD: u32 = 1;

pub struct NormalizationKernelCubins {
    out_dir: PathBuf,
}

impl NormalizationKernelCubins {
    pub fn of_out_dir() -> Result<Self, NormalizationKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(NormalizationKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), NormalizationKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: vec![MacroDefinition {
                name: "MIST_RMS_NORM_MAX_VECTORS_PER_THREAD",
                value: RMS_NORM_MAX_VECTORS_PER_THREAD,
            }],
        }
        .build(&self.out_dir)
        .map_err(NormalizationKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("rms_norm_max_vectors_per_thread.rs"),
                format!("{RMS_NORM_MAX_VECTORS_PER_THREAD}"),
            )
            .map_err(NormalizationKernelBuildScriptError::RmsNormMaxVectorsPerThreadNotWritten)
        })
    }
}
