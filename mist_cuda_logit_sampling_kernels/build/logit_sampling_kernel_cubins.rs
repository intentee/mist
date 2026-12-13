use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::logit_sampling_kernel_build_script_error::LogitSamplingKernelBuildScriptError;

const KERNEL_NAMES: [&str; 3] = [
    "sample_logit_rows",
    "sample_logit_rows_from_pass1",
    "sample_logit_rows_split_pass1",
];

pub struct LogitSamplingKernelCubins {
    out_dir: PathBuf,
}

impl LogitSamplingKernelCubins {
    pub fn of_out_dir() -> Result<Self, LogitSamplingKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(LogitSamplingKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), LogitSamplingKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(LogitSamplingKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
