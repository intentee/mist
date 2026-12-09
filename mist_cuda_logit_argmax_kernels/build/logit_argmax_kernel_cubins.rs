use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;

use crate::logit_argmax_kernel_build_script_error::LogitArgmaxKernelBuildScriptError;

const KERNEL_NAMES: [&str; 1] = ["highest_vocabulary_logit_rows"];

pub struct LogitArgmaxKernelCubins {
    out_dir: PathBuf,
}

impl LogitArgmaxKernelCubins {
    pub fn of_out_dir() -> Result<Self, LogitArgmaxKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(LogitArgmaxKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), LogitArgmaxKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(LogitArgmaxKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
