use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;

use crate::fixture_kernel_build_script_error::FixtureKernelBuildScriptError;

const KERNEL_NAMES: [&str; 5] = [
    "dynamic_shared_memory_bytes_past_an_attribute_value",
    "dynamic_shared_memory_bytes_past_the_device",
    "dynamic_shared_memory_bytes_stored_in_eight_bytes",
    "trap",
    "without_dynamic_shared_memory_bytes",
];

pub struct FixtureKernelCubins {
    out_dir: PathBuf,
}

impl FixtureKernelCubins {
    pub fn of_out_dir() -> Result<Self, FixtureKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(FixtureKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), FixtureKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(FixtureKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
