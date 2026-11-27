use std::env;
use std::path::PathBuf;

use std::fs;

use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;

use crate::kernel_build_script_error::KernelBuildScriptError;

const KERNEL_NAMES: [&str; 20] = [
    "add_elements",
    "attend_heads",
    "causal_convolve_channels",
    "f32_affine_rows",
    "f32_layer_norm_rows",
    "f32_weight_logit_rows",
    "gated_delta_rule_heads",
    "gated_rms_norm_rows",
    "gather_embedding_rows",
    "gather_f32_embedding_rows",
    "l2_normalize_rows",
    "layer_norm_rows",
    "linear_rows",
    "logit_rows",
    "low_rank_updated_linear_rows",
    "rms_norm_rows",
    "rotate_heads",
    "sigmoid_gate_elements",
    "swiglu_elements",
    "write_kv_cells",
];

pub struct KernelCubins {
    out_dir: PathBuf,
}

impl KernelCubins {
    pub fn of_out_dir() -> Result<Self, KernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(KernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), KernelBuildScriptError> {
        let cuda_toolkit = CudaToolkit::Cuda13_2;

        KERNEL_NAMES
            .into_iter()
            .try_for_each(|kernel_name| {
                NvccCubinCompilation {
                    source_path: PathBuf::from("kernels").join(format!("{kernel_name}.cu")),
                    cubin_path: self.out_dir.join(format!("{kernel_name}.cubin")),
                    gpu_architecture: CudaGpuArchitecture::Sm120,
                    cuda_toolkit,
                }
                .compile()
            })
            .map_err(KernelBuildScriptError::KernelNotCompiled)
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("kernels_cuda_toolkit_version.rs"),
                    format!(
                        "CudaVersion {{ major: {}, minor: {} }}",
                        cuda_toolkit.major_version(),
                        cuda_toolkit.minor_version()
                    ),
                )
                .map_err(KernelBuildScriptError::KernelsCudaToolkitVersionNotWritten)
            })
    }
}
