use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;

use crate::normalization_kernel_build_script_error::NormalizationKernelBuildScriptError;

const KERNEL_NAMES: [&str; 7] = [
    "add_rms_norm_and_quantize_fp8_e4m3_rows",
    "add_rms_norm_and_quantize_nvfp4_rows",
    "add_rms_norm_rows",
    "f32_layer_norm_rows",
    "gated_rms_norm_rows",
    "layer_norm_rows",
    "rms_norm_rows",
];
/// The most 16-byte vectors of 8 BF16 columns one thread of the kernels including `rms_norm_vectors.cuh` holds: the widest catalogued hidden row, `hidden_size` 5,120 of `mist_model_variant_qwen3_8_27b`, is 640 vectors, fewer than the `MAX_THREADS_PER_BLOCK` of 1,024.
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
            system_include_directories: Vec::new(),
            macro_definitions: vec![
                MacroDefinition {
                    name: "MIST_MAX_THREADS_PER_BLOCK".to_owned(),
                    value: i64::from(MAX_THREADS_PER_BLOCK),
                },
                MacroDefinition {
                    name: "MIST_RMS_NORM_MAX_VECTORS_PER_THREAD".to_owned(),
                    value: i64::from(RMS_NORM_MAX_VECTORS_PER_THREAD),
                },
            ],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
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
