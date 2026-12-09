use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;

use crate::activation_quantization_kernel_build_script_error::ActivationQuantizationKernelBuildScriptError;

/// The most 16-byte input vectors one FP8 token-quantization thread holds: the 27B's 17,408-column MLP rows are 2,176 vectors over a 1,024-thread block (TODO.md, "Coefficient prefetch and vector FP8 quantization").
const FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD: u32 = 3;
const KERNEL_NAMES: [&str; 2] = ["quantize_fp8_e4m3_token_rows", "quantize_nvfp4_token_rows"];

pub struct ActivationQuantizationKernelCubins {
    out_dir: PathBuf,
}

impl ActivationQuantizationKernelCubins {
    pub fn of_out_dir() -> Result<Self, ActivationQuantizationKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(ActivationQuantizationKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), ActivationQuantizationKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            system_include_directories: Vec::new(),
            macro_definitions: vec![
                MacroDefinition {
                    name: "MIST_VECTOR_ACCESS_BYTES".to_owned(),
                    value: i64::from(VECTOR_ACCESS_BYTES),
                },
                MacroDefinition {
                    name: "MIST_FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD"
                        .to_owned(),
                    value: i64::from(FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD),
                },
            ],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(ActivationQuantizationKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("fp8_e4m3_token_quantization_max_input_vectors_per_thread.rs"),
                format!("{FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD}"),
            )
            .map_err(
                ActivationQuantizationKernelBuildScriptError::Fp8E4m3TokenQuantizationMaxInputVectorsPerThreadNotWritten,
            )
        })
    }
}
