use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::qwen4_mtp_chain_kernel_build_script_error::Qwen4MtpChainKernelBuildScriptError;

const KERNEL_NAMES: [&str; 2] = [
    "qwen4_mtp_advance_chain_step",
    "qwen4_mtp_gather_slot_hyper_states",
];

pub struct Qwen4MtpChainKernelCubins {
    out_dir: PathBuf,
}

impl Qwen4MtpChainKernelCubins {
    pub fn of_out_dir() -> Result<Self, Qwen4MtpChainKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Qwen4MtpChainKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Qwen4MtpChainKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Qwen4MtpChainKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
