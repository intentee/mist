use std::env;
use std::path::PathBuf;

use std::fs;

use mist_cuda_build::clang_compile_command::ClangCompileCommand;
use mist_cuda_build::clang_version::ClangVersion;
use mist_cuda_build::cuda_cpp_standard::CudaCppStandard;
use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_fp8_e4m3_token_quantization::fp8_e4m3_token_row::Fp8E4m3TokenRow;

use crate::kernel_build_script_error::KernelBuildScriptError;

const PROJECTION_TILE_ROWS: u32 = 8;
const PROJECTION_TILE_WARPS: u32 = 4;
const PROJECTION_TILE_COLUMNS_PER_WARP: u32 = 8;
const PROJECTION_TILE_CHUNK_INPUT_COLUMNS: u32 = 128;
const PROJECTION_TILE_VECTOR_LOAD_BYTES: u32 = 16;
const DELTA_RULE_COLUMN_PART_ROWS: u32 = 16;
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;
const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: u32 = 4;
const PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS: u32 = 4;
const PROJECTION_ROWS_KERNEL_NVFP4_UNROLLED_CHUNKS: u32 = 8;
const MAX_THREADS_PER_BLOCK: u32 = 1_024;
const MAX_EXPERT_COUNT: u32 = 1_024;
const MAX_EXPERTS_PER_TOKEN: u32 = 32;

const KERNEL_NAMES: [&str; 39] = [
    "add_rms_norm_rows",
    "attend_heads_over_bf16_kv_cells",
    "attend_heads_over_fp8_e4m3_kv_cells",
    "combine_expert_outputs",
    "convolve_channels_and_derive_token_gates",
    "f32_affine_row_tiles",
    "f32_affine_rows",
    "f32_layer_norm_rows",
    "f32_weight_logit_row_tiles",
    "f32_weight_logit_rows",
    "fp8_e4m3_linear_rows",
    "gated_delta_rule_heads",
    "gated_rms_norm_rows",
    "gather_embedding_rows",
    "gather_f32_embedding_rows",
    "group_expert_assignments",
    "highest_vocabulary_logit_rows",
    "l2_normalize_heads",
    "layer_norm_rows",
    "linear_row_tiles",
    "linear_rows",
    "logit_row_tiles",
    "logit_rows",
    "low_rank_updated_linear_row_tiles",
    "low_rank_updated_linear_rows",
    "nvfp4_expert_linear_row_tiles",
    "nvfp4_expert_linear_rows",
    "nvfp4_linear_row_tiles",
    "nvfp4_linear_rows",
    "quantize_fp8_e4m3_token_rows",
    "rms_norm_rows",
    "rotate_heads",
    "route_tokens",
    "split_output_linear_row_tiles",
    "split_output_linear_rows",
    "sigmoid_gate_elements",
    "swiglu_rows",
    "write_bf16_kv_cells",
    "write_fp8_e4m3_kv_cells",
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
        let compilations: Vec<NvccCubinCompilation> = KERNEL_NAMES
            .into_iter()
            .map(|kernel_name| NvccCubinCompilation {
                source_path: PathBuf::from("kernels").join(format!("{kernel_name}.cu")),
                cubin_path: self.out_dir.join(format!("{kernel_name}.cubin")),
                gpu_architecture: CudaGpuArchitecture::Sm120a,
                cuda_toolkit,
                cpp_standard: CudaCppStandard::Cpp17,
                pre_include_header_path: PathBuf::from("kernels").join("pinned_toolchain.cuh"),
                macro_definitions: Self::kernel_macro_definitions(),
            })
            .collect();

        compilations
            .iter()
            .try_for_each(NvccCubinCompilation::compile)
            .map_err(KernelBuildScriptError::KernelNotCompiled)
            .and_then(|()| {
                env::current_dir().map_err(KernelBuildScriptError::PackageDirectoryNotKnown)
            })
            .and_then(|package_directory| {
                serde_json::to_vec_pretty(
                    &compilations
                        .iter()
                        .map(|compilation| {
                            compilation.clang_compile_command(
                                package_directory.clone(),
                                ClangVersion::Clang22_1_8,
                            )
                        })
                        .collect::<Vec<ClangCompileCommand>>(),
                )
                .map_err(KernelBuildScriptError::CompileCommandsNotSerialized)
            })
            .and_then(|compile_commands| {
                fs::write(self.out_dir.join("compile_commands.json"), compile_commands)
                    .map_err(KernelBuildScriptError::CompileCommandsNotWritten)
            })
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
                        "ProjectionTile {{ rows: {PROJECTION_TILE_ROWS}, warps: {PROJECTION_TILE_WARPS}, columns_per_warp: {PROJECTION_TILE_COLUMNS_PER_WARP}, chunk_input_columns: {PROJECTION_TILE_CHUNK_INPUT_COLUMNS}, vector_load_bytes: {PROJECTION_TILE_VECTOR_LOAD_BYTES} }}"
                    ),
                )
                .map_err(KernelBuildScriptError::ProjectionTileNotWritten)
            })
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("mixture_of_experts_limits.rs"),
                    format!(
                        "MixtureOfExpertsLimits {{ max_expert_count: {MAX_EXPERT_COUNT}, max_experts_per_token: {MAX_EXPERTS_PER_TOKEN} }}"
                    ),
                )
                .map_err(KernelBuildScriptError::MixtureOfExpertsLimitsNotWritten)
            })
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("max_threads_per_block.rs"),
                    format!("{MAX_THREADS_PER_BLOCK}"),
                )
                .map_err(KernelBuildScriptError::MaxThreadsPerBlockNotWritten)
            })
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("delta_rule_column_part_rows.rs"),
                    format!("{DELTA_RULE_COLUMN_PART_ROWS}"),
                )
                .map_err(KernelBuildScriptError::DeltaRuleColumnPartRowsNotWritten)
            })
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("projection_rows_kernel_rows_per_group.rs"),
                    format!("{PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP}"),
                )
                .map_err(KernelBuildScriptError::ProjectionRowsKernelRowsPerGroupNotWritten)
            })
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("split_output_segment_count.rs"),
                    format!("{SPLIT_OUTPUT_SEGMENT_COUNT}"),
                )
                .map_err(KernelBuildScriptError::SplitOutputSegmentCountNotWritten)
            })
    }

    fn kernel_macro_definitions() -> Vec<MacroDefinition> {
        vec![
            MacroDefinition {
                name: "MIST_FP8_E4M3_MAX_FINITE_MAGNITUDE_F32_BITS".to_owned(),
                value: i64::from(F8E4m3Dtype::max_finite_magnitude().to_bits()),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_MINIMUM_ALLOWED_TOKEN_SCALE_F32_BITS".to_owned(),
                value: i64::from(Fp8E4m3TokenRow::minimum_allowed_scale().to_bits()),
            },
            MacroDefinition {
                name: "MIST_DELTA_RULE_COLUMN_PART_ROWS".to_owned(),
                value: i64::from(DELTA_RULE_COLUMN_PART_ROWS),
            },
            MacroDefinition {
                name: "MIST_MAX_EXPERT_COUNT".to_owned(),
                value: i64::from(MAX_EXPERT_COUNT),
            },
            MacroDefinition {
                name: "MIST_MAX_EXPERTS_PER_TOKEN".to_owned(),
                value: i64::from(MAX_EXPERTS_PER_TOKEN),
            },
            MacroDefinition {
                name: "MIST_MAX_THREADS_PER_BLOCK".to_owned(),
                value: i64::from(MAX_THREADS_PER_BLOCK),
            },
            MacroDefinition {
                name: "MIST_SPLIT_OUTPUT_SEGMENT_COUNT".to_owned(),
                value: i64::from(SPLIT_OUTPUT_SEGMENT_COUNT),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP".to_owned(),
                value: i64::from(PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS".to_owned(),
                value: i64::from(PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_ROWS_KERNEL_NVFP4_UNROLLED_CHUNKS".to_owned(),
                value: i64::from(PROJECTION_ROWS_KERNEL_NVFP4_UNROLLED_CHUNKS),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_TILE_ROWS".to_owned(),
                value: i64::from(PROJECTION_TILE_ROWS),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_TILE_WARPS".to_owned(),
                value: i64::from(PROJECTION_TILE_WARPS),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_TILE_COLUMNS_PER_WARP".to_owned(),
                value: i64::from(PROJECTION_TILE_COLUMNS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_TILE_CHUNK_INPUT_COLUMNS".to_owned(),
                value: i64::from(PROJECTION_TILE_CHUNK_INPUT_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_PROJECTION_TILE_VECTOR_LOAD_BYTES".to_owned(),
                value: i64::from(PROJECTION_TILE_VECTOR_LOAD_BYTES),
            },
        ]
    }
}
