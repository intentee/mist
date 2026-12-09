use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;

use crate::swiglu_kernel_build_script_error::SwigluKernelBuildScriptError;

const KERNEL_NAMES: [&str; 2] = ["swiglu_and_quantize_nvfp4_rows", "swiglu_rows"];

pub struct SwigluKernelCubins {
    out_dir: PathBuf,
}

impl SwigluKernelCubins {
    pub fn of_out_dir() -> Result<Self, SwigluKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(SwigluKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), SwigluKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(SwigluKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
