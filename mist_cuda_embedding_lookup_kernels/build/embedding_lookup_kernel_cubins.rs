use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;

use crate::embedding_lookup_kernel_build_script_error::EmbeddingLookupKernelBuildScriptError;

const KERNEL_NAMES: [&str; 2] = ["gather_embedding_rows", "gather_f32_embedding_rows"];

pub struct EmbeddingLookupKernelCubins {
    out_dir: PathBuf,
}

impl EmbeddingLookupKernelCubins {
    pub fn of_out_dir() -> Result<Self, EmbeddingLookupKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(EmbeddingLookupKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), EmbeddingLookupKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(EmbeddingLookupKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
