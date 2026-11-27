use std::env;
use std::path::PathBuf;

use std::fs;

use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;
use mist_cuda_build::nvcc_macro_definition::NvccMacroDefinition;

use crate::kernel_build_script_error::KernelBuildScriptError;

const PROJECTION_TILE_ROWS: u32 = 8;
const PROJECTION_TILE_WARPS: u32 = 4;
const PROJECTION_TILE_COLUMNS_PER_WARP: u32 = 8;
const PROJECTION_TILE_CHUNK_INPUT_COLUMNS: u32 = 256;
const PROJECTION_TILE_VECTOR_LOAD_BYTES: u32 = 16;

const KERNEL_NAMES: [&str; 26] = [
    "add_elements",
    "attend_heads",
    "causal_convolve_channels",
    "f32_affine_row_tiles",
    "f32_affine_rows",
    "f32_layer_norm_rows",
    "f32_weight_logit_row_tiles",
    "f32_weight_logit_rows",
    "gated_delta_rule_heads",
    "gated_rms_norm_rows",
    "gather_embedding_rows",
    "gather_f32_embedding_rows",
    "highest_vocabulary_logit_rows",
    "l2_normalize_rows",
    "layer_norm_rows",
    "linear_row_tiles",
    "linear_rows",
    "logit_row_tiles",
    "logit_rows",
    "low_rank_updated_linear_row_tiles",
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
                    macro_definitions: Self::projection_tile_macro_definitions(),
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
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("projection_tile.rs"),
                    format!(
                        "ProjectionTile {{ rows: {PROJECTION_TILE_ROWS}, warps: {PROJECTION_TILE_WARPS}, columns_per_warp: {PROJECTION_TILE_COLUMNS_PER_WARP}, vector_load_bytes: {PROJECTION_TILE_VECTOR_LOAD_BYTES} }}"
                    ),
                )
                .map_err(KernelBuildScriptError::ProjectionTileNotWritten)
            })
    }

    fn projection_tile_macro_definitions() -> Vec<NvccMacroDefinition> {
        vec![
            NvccMacroDefinition {
                name: "MIST_PROJECTION_TILE_ROWS".to_owned(),
                value: PROJECTION_TILE_ROWS,
            },
            NvccMacroDefinition {
                name: "MIST_PROJECTION_TILE_WARPS".to_owned(),
                value: PROJECTION_TILE_WARPS,
            },
            NvccMacroDefinition {
                name: "MIST_PROJECTION_TILE_COLUMNS_PER_WARP".to_owned(),
                value: PROJECTION_TILE_COLUMNS_PER_WARP,
            },
            NvccMacroDefinition {
                name: "MIST_PROJECTION_TILE_CHUNK_INPUT_COLUMNS".to_owned(),
                value: PROJECTION_TILE_CHUNK_INPUT_COLUMNS,
            },
            NvccMacroDefinition {
                name: "MIST_PROJECTION_TILE_VECTOR_LOAD_BYTES".to_owned(),
                value: PROJECTION_TILE_VECTOR_LOAD_BYTES,
            },
        ]
    }
}
