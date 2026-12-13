use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;

use crate::qwen4_hyper_connection_kernel_build_script_error::Qwen4HyperConnectionKernelBuildScriptError;

const KERNEL_NAMES: [&str; 8] = [
    "qwen4_add_broadcast_to_hyper_streams",
    "qwen4_expand_hyper_streams",
    "qwen4_grouped_rms_norm_rows",
    "qwen4_hyper_mix_down_silu",
    "qwen4_hyper_stream_inject",
    "qwen4_hyper_stream_mix",
    "qwen4_hyper_stream_mix_from_logits",
    "qwen4_scale_silu_rows",
];

pub struct Qwen4HyperConnectionKernelCubins {
    out_dir: PathBuf,
}

impl Qwen4HyperConnectionKernelCubins {
    pub fn of_out_dir() -> Result<Self, Qwen4HyperConnectionKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(Qwen4HyperConnectionKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), Qwen4HyperConnectionKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: Vec::new(),
            system_include_directories: Vec::new(),
            macro_definitions: Vec::new(),
        }
        .build(&self.out_dir)
        .map_err(Qwen4HyperConnectionKernelBuildScriptError::KernelPackageNotBuilt)
    }
}
