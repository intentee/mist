use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::qwen4_moe_kernel_build_script_error::Qwen4MoeKernelBuildScriptError;

const KERNEL_NAMES: [&str; 4] = [
    "qwen4_add_gated_shared_expert",
    "qwen4_bf16_expert_linear_gathering_rows",
    "qwen4_bf16_expert_linear_grouped_rows",
    "qwen4_route_tokens",
];

pub struct Qwen4MoeKernelCubins {
    out_dir: PathBuf,
}

impl Qwen4MoeKernelCubins {
    pub fn of_out_dir() -> Result<Self, Qwen4MoeKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Qwen4MoeKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Qwen4MoeKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Qwen4MoeKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
