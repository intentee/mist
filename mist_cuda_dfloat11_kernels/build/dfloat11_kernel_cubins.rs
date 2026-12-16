use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::dfloat11_kernel_build_script_error::Dfloat11KernelBuildScriptError;

const KERNEL_NAMES: [&str; 1] = ["dfloat11_decompress_bf16"];

pub struct Dfloat11KernelCubins {
    out_dir: PathBuf,
}

impl Dfloat11KernelCubins {
    pub fn of_out_dir() -> Result<Self, Dfloat11KernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Dfloat11KernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Dfloat11KernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Dfloat11KernelBuildScriptError::KernelPackageNotBuilt)
    }
}
