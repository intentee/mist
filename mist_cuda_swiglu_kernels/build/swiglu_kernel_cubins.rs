use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;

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
            system_include_directories: Vec::new(),
            macro_definitions: vec![MacroDefinition {
                name: "MIST_VECTOR_ACCESS_BYTES".to_owned(),
                value: i64::from(VECTOR_ACCESS_BYTES),
            }],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(SwigluKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
