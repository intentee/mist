use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::qwen4_ple_kernel_build_script_error::Qwen4PleKernelBuildScriptError;

const KERNEL_NAMES: [&str; 4] = [
    "qwen4_dequantize_fp8_ngram_rows",
    "qwen4_ple_commit_conv_history",
    "qwen4_ple_dilated_conv1d_silu_add",
    "qwen4_ple_signed_sqrt_gate",
];

pub struct Qwen4PleKernelCubins {
    out_dir: PathBuf,
}

impl Qwen4PleKernelCubins {
    pub fn of_out_dir() -> Result<Self, Qwen4PleKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Qwen4PleKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Qwen4PleKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Qwen4PleKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
