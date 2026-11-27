mod kernel_build_script_error;

use std::env;
use std::path::PathBuf;

use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;

use crate::kernel_build_script_error::KernelBuildScriptError;

fn main() -> Result<(), KernelBuildScriptError> {
    println!("cargo::rerun-if-changed=build");
    println!("cargo::rerun-if-changed=kernels");

    env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or(KernelBuildScriptError::OutDirNotSet)
        .and_then(|out_dir| {
            [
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
                "write_key_value_slots",
            ]
            .into_iter()
            .try_for_each(|kernel_name| {
                NvccCubinCompilation {
                    source_path: PathBuf::from("kernels").join(format!("{kernel_name}.cu")),
                    cubin_path: out_dir.join(format!("{kernel_name}.cubin")),
                    gpu_architecture: CudaGpuArchitecture::Sm120,
                }
                .compile()
            })
            .map_err(KernelBuildScriptError::KernelNotCompiled)
        })
}
