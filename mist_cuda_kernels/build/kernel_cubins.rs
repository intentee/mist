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
use mist_gptq::constants::CHOLESKY_BLOCK_COLUMNS;
use mist_nvfp4_token_quantization::reciprocal_of_largest_e2m1_magnitude::reciprocal_of_largest_e2m1_magnitude;

use crate::kernel_build_script_error::KernelBuildScriptError;

const PROJECTION_TILE_ROWS: u32 = 8;
const PROJECTION_TILE_WARPS: u32 = 4;
const PROJECTION_TILE_COLUMNS_PER_WARP: u32 = 8;
const PROJECTION_TILE_CHUNK_INPUT_COLUMNS: u32 = 128;
const PROJECTION_TILE_VECTOR_LOAD_BYTES: u32 = 16;
const MMA_OUTPUT_COLUMNS_PER_WARP: u32 = 16;
const MMA_ACTIVATION_ROWS_PER_FRAGMENT: u32 = 8;
const MMA_K_GROUP_ROW_BYTES: u32 = 32;
const MMA_CHAIN_SEGMENT_COUNT: u32 = 8;
const ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD: u32 = 5;
const FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD: u32 = 3;
const MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH: u32 = 4;
const MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
const MMA_TALL_TILE_ROW_FRAGMENTS: u32 = 4;
const MMA_TALL_TILES_MAX_CALL_ROWS: u32 = 64;
const MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 4;
const MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 1;
const MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
const MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
const MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 8;
const MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 2;
const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
const MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
const MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 3;
const MMA_ROW_GRID_TILE_STAGING_WARPS: u32 = 1;
const MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 2;
const NVFP4_EXPERT_TILE_MMA_WARPS: u32 = 8;
const NVFP4_EXPERT_TILE_ROW_FRAGMENTS: u32 = 4;
const NVFP4_EXPERT_TILE_CHUNK_BUFFERS: u32 = 2;
const DELTA_RULE_CHUNK_TOKENS: u32 = 8;
const DELTA_RULE_COLUMN_PART_ROWS: u32 = 16;
const DELTA_RULE_BLOCK_COLUMNS: u32 = 16;
const DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION: u32 = 128;
const CONVOLUTION_TOKEN_CHUNK_TOKENS: u32 = 64;
const ATTENTION_KEY_TILE_KEYS: u32 = 64;
const ATTENTION_KEY_SPLIT_KEYS: u32 = 512;
const ATTENTION_QUERY_TILE_MAX_TOKENS: u32 = 16;
const ATTENTION_MAX_HEAD_DIMENSION: u32 = 256;
const ATTENTION_WARPS: u32 = 4;
const ATTENTION_MMA_ROWS: u32 = 16;
const ATTENTION_MMA_COLUMNS: u32 = 8;
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;
const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: u32 = 4;
const PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS: u32 = 4;
const MAX_THREADS_PER_BLOCK: u32 = 1_024;
const MAX_EXPERT_COUNT: u32 = 1_024;
const MAX_EXPERTS_PER_TOKEN: u32 = 32;
/// Columns of one Gram accumulation tile: two staged 16-row x 64-column f32 tiles take 8 KiB of the 48 KiB of static shared memory of a thread block.
const GRAM_TILE_COLUMNS: u32 = 64;
/// Rows of the token chunk a Gram accumulation tile stages at once.
const GRAM_STAGED_ROWS: u32 = 16;
/// Threads along each side of a Gram accumulation tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const GRAM_THREADS_PER_TILE_SIDE: u32 = 16;
/// Threads of a Cholesky panel block, one per panel column: 8 warps.
const CHOLESKY_PANEL_THREADS_PER_BLOCK: u32 = 256;
/// Columns of one trailing-update tile of the Cholesky factorization: two staged 64 x 64 f32 panel tiles take 32 KiB of the 48 KiB of static shared memory of a thread block.
const CHOLESKY_TRAILING_TILE_COLUMNS: u32 = 64;
/// Threads along each side of a Cholesky trailing-update tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE: u32 = 16;
/// Threads of a GPTQ block sweep, one per weight row: 8 warps.
const GPTQ_SWEEP_THREADS_PER_BLOCK: u32 = 256;
/// Positions and rows of one GPTQ pending-update tile: staged 64 x 64 f32 Cholesky-factor and working-weight tiles take 32 KiB of the 48 KiB of static shared memory of a thread block.
const GPTQ_PENDING_UPDATE_TILE_SIDE: u32 = 64;
/// Block positions a GPTQ pending-update tile stages at once, the side of its staged tiles.
const GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS: u32 = 64;
/// Threads along each side of a GPTQ pending-update tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE: u32 = 16;

const KERNEL_NAMES: [&str; 68] = [
    "add_rms_norm_and_quantize_fp8_e4m3_rows",
    "add_rms_norm_and_quantize_nvfp4_rows",
    "add_rms_norm_rows",
    "attend_heads_over_bf16_kv_cells",
    "attend_heads_over_fp8_e4m3_kv_cells",
    "combine_expert_outputs",
    "convolve_channels_and_derive_token_gates",
    "derive_rotary_cosines_and_sines",
    "f32_affine_row_tiles",
    "f32_affine_rows",
    "f32_layer_norm_rows",
    "f32_weight_logit_row_tiles",
    "f32_weight_logit_rows",
    "fp8_e4m3_linear_mma_short_tiles",
    "fp8_e4m3_linear_mma_row_grid_tiles",
    "fp8_e4m3_linear_mma_tall_tiles",
    "fp8_e4m3_split_output_linear_mma_short_tiles",
    "fp8_e4m3_split_output_linear_mma_row_grid_tiles",
    "fp8_e4m3_split_output_linear_mma_tall_tiles",
    "gated_delta_rule_heads",
    "gated_delta_rule_heads_of_one_new_token_per_sequence",
    "gated_rms_norm_rows",
    "gather_embedding_rows",
    "gather_f32_embedding_rows",
    "group_expert_assignments",
    "highest_vocabulary_logit_rows",
    "layer_norm_rows",
    "linear_mma_short_tiles",
    "linear_mma_row_grid_tiles",
    "linear_mma_tall_tiles",
    "logit_mma_short_tiles",
    "logit_mma_row_grid_tiles",
    "logit_mma_tall_tiles",
    "low_rank_updated_linear_row_tiles",
    "low_rank_updated_linear_rows",
    "normalize_and_rotate_attention_heads",
    "normalize_delta_rule_heads_and_derive_chunk_coefficients",
    "nvfp4_expert_linear_mma_tiles",
    "nvfp4_expert_linear_mma_tiles_gathering_token_rows",
    "nvfp4_linear_mma_short_tiles",
    "nvfp4_linear_mma_row_grid_tiles",
    "nvfp4_linear_mma_tall_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    "quantize_fp8_e4m3_token_rows",
    "quantize_nvfp4_token_rows",
    "rms_norm_rows",
    "route_tokens",
    "split_output_linear_mma_short_tiles",
    "split_output_linear_mma_row_grid_tiles",
    "split_output_linear_mma_tall_tiles",
    "sigmoid_gate_elements",
    "swiglu_and_quantize_nvfp4_grouped_rows",
    "swiglu_and_quantize_nvfp4_rows",
    "swiglu_rows",
    "write_bf16_kv_cells",
    "write_fp8_e4m3_kv_cells",
    "accumulate_running_absolute_maximum_of_rows",
    "accumulate_gptq_block_errors_into_pending_updates",
    "accumulate_upper_triangle_of_column_gram",
    "factor_cholesky_diagonal_block",
    "scatter_rows",
    "solve_cholesky_panel",
    "sweep_gptq_column_block_to_fp8_e4m3",
    "sweep_gptq_column_block_to_nvfp4",
    "update_cholesky_trailing_rows",
    "round_doubles_to_floats",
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
        let temporary_directory = self.out_dir.join("nvcc-temporary-files");

        let compilations: Vec<NvccCubinCompilation> = KERNEL_NAMES
            .into_iter()
            .map(|kernel_name| NvccCubinCompilation {
                source_path: PathBuf::from("kernels").join(format!("{kernel_name}.cu")),
                cubin_path: self.out_dir.join(format!("{kernel_name}.cubin")),
                gpu_architecture: CudaGpuArchitecture::Sm120a,
                cuda_toolkit,
                cpp_standard: CudaCppStandard::Cpp17,
                pre_include_header_path: PathBuf::from("kernels").join("pinned_toolchain.cuh"),
                system_include_directories: vec![
                    PathBuf::from("..")
                        .join("vendor")
                        .join("cutlass")
                        .join("include"),
                ],
                macro_definitions: Self::all_kernel_macro_definitions(),
                temporary_directory: temporary_directory.clone(),
            })
            .collect();

        fs::create_dir_all(&temporary_directory)
            .map_err(KernelBuildScriptError::NvccTemporaryDirectoryNotCreated)
            .and_then(|()| {
                let compiled = compilations
                    .iter()
                    .try_for_each(NvccCubinCompilation::compile)
                    .map_err(KernelBuildScriptError::KernelNotCompiled);
                let temporary_directory_removed = fs::remove_dir_all(&temporary_directory)
                    .map_err(KernelBuildScriptError::NvccTemporaryDirectoryNotRemoved);

                compiled.and(temporary_directory_removed)
            })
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
            .and_then(|()| self.write_generated_rust_constants(cuda_toolkit))
    }

    fn all_kernel_macro_definitions() -> Vec<MacroDefinition> {
        [
            Self::attention_macro_definitions(),
            Self::projection_macro_definitions(),
            Self::mma_tile_macro_definitions(),
            Self::offline_quantization_macro_definitions(),
        ]
        .concat()
    }

    fn attention_macro_definitions() -> Vec<MacroDefinition> {
        vec![
            MacroDefinition {
                name: "MIST_ATTENTION_KEY_TILE_KEYS".to_owned(),
                value: i64::from(ATTENTION_KEY_TILE_KEYS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_KEY_SPLIT_KEYS".to_owned(),
                value: i64::from(ATTENTION_KEY_SPLIT_KEYS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_QUERY_TILE_MAX_TOKENS".to_owned(),
                value: i64::from(ATTENTION_QUERY_TILE_MAX_TOKENS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_MAX_HEAD_DIMENSION".to_owned(),
                value: i64::from(ATTENTION_MAX_HEAD_DIMENSION),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_WARPS".to_owned(),
                value: i64::from(ATTENTION_WARPS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_MMA_ROWS".to_owned(),
                value: i64::from(ATTENTION_MMA_ROWS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_MMA_COLUMNS".to_owned(),
                value: i64::from(ATTENTION_MMA_COLUMNS),
            },
        ]
    }

    fn cholesky_block_columns() -> u32 {
        u32::from(CHOLESKY_BLOCK_COLUMNS.get())
    }

    fn mma_tile_macro_definitions() -> Vec<MacroDefinition> {
        vec![
            MacroDefinition {
                name: "MIST_MMA_OUTPUT_COLUMNS_PER_WARP".to_owned(),
                value: i64::from(MMA_OUTPUT_COLUMNS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES),
            },
            MacroDefinition {
                name: "MIST_MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS".to_owned(),
                value: i64::from(MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS),
            },
            MacroDefinition {
                name: "MIST_MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS".to_owned(),
                value: i64::from(MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_STAGING_WARPS".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_STAGING_WARPS),
            },
            MacroDefinition {
                name: "MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP".to_owned(),
                value: i64::from(MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP".to_owned(),
                value: i64::from(MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP),
            },
            MacroDefinition {
                name: "MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS".to_owned(),
                value: i64::from(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS),
            },
            MacroDefinition {
                name: "MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS".to_owned(),
                value: i64::from(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_MMA_ACTIVATION_ROWS_PER_FRAGMENT".to_owned(),
                value: i64::from(MMA_ACTIVATION_ROWS_PER_FRAGMENT),
            },
            MacroDefinition {
                name: "MIST_MMA_K_GROUP_ROW_BYTES".to_owned(),
                value: i64::from(MMA_K_GROUP_ROW_BYTES),
            },
            MacroDefinition {
                name: "MIST_MMA_CHAIN_SEGMENT_COUNT".to_owned(),
                value: i64::from(MMA_CHAIN_SEGMENT_COUNT),
            },
            MacroDefinition {
                name: "MIST_NVFP4_EXPERT_TILE_MMA_WARPS".to_owned(),
                value: i64::from(NVFP4_EXPERT_TILE_MMA_WARPS),
            },
            MacroDefinition {
                name: "MIST_NVFP4_EXPERT_TILE_CHUNK_BUFFERS".to_owned(),
                value: i64::from(NVFP4_EXPERT_TILE_CHUNK_BUFFERS),
            },
            MacroDefinition {
                name: "MIST_NVFP4_EXPERT_TILE_ROW_FRAGMENTS".to_owned(),
                value: i64::from(NVFP4_EXPERT_TILE_ROW_FRAGMENTS),
            },
            MacroDefinition {
                name: "MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES".to_owned(),
                value: i64::from(MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES),
            },
            MacroDefinition {
                name: "MIST_MMA_TALL_TILE_ROW_FRAGMENTS".to_owned(),
                value: i64::from(MMA_TALL_TILE_ROW_FRAGMENTS),
            },
            MacroDefinition {
                name: "MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH".to_owned(),
                value: i64::from(MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH),
            },
        ]
    }

    fn offline_quantization_macro_definitions() -> Vec<MacroDefinition> {
        [
            ("MIST_GRAM_TILE_COLUMNS", GRAM_TILE_COLUMNS),
            ("MIST_GRAM_STAGED_ROWS", GRAM_STAGED_ROWS),
            (
                "MIST_GRAM_THREADS_PER_TILE_SIDE",
                GRAM_THREADS_PER_TILE_SIDE,
            ),
            (
                "MIST_CHOLESKY_BLOCK_COLUMNS",
                Self::cholesky_block_columns(),
            ),
            (
                "MIST_CHOLESKY_TRAILING_TILE_COLUMNS",
                CHOLESKY_TRAILING_TILE_COLUMNS,
            ),
            (
                "MIST_CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE",
                CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE,
            ),
            (
                "MIST_GPTQ_PENDING_UPDATE_TILE_SIDE",
                GPTQ_PENDING_UPDATE_TILE_SIDE,
            ),
            (
                "MIST_GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS",
                GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS,
            ),
            (
                "MIST_GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE",
                GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE,
            ),
        ]
        .into_iter()
        .map(|(name, value)| MacroDefinition {
            name: name.to_owned(),
            value: i64::from(value),
        })
        .collect()
    }

    fn projection_macro_definitions() -> Vec<MacroDefinition> {
        vec![
            MacroDefinition {
                name: "MIST_ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD".to_owned(),
                value: i64::from(ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD".to_owned(),
                value: i64::from(FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_MAX_FINITE_MAGNITUDE_F32_BITS".to_owned(),
                value: i64::from(F8E4m3Dtype::max_finite_magnitude().to_bits()),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_MINIMUM_ALLOWED_TOKEN_SCALE_F32_BITS".to_owned(),
                value: i64::from(Fp8E4m3TokenRow::minimum_allowed_scale().to_bits()),
            },
            MacroDefinition {
                name: "MIST_NVFP4_RECIPROCAL_OF_LARGEST_E2M1_MAGNITUDE_F32_BITS".to_owned(),
                value: i64::from(reciprocal_of_largest_e2m1_magnitude().to_bits()),
            },
            MacroDefinition {
                name: "MIST_DELTA_RULE_CHUNK_TOKENS".to_owned(),
                value: i64::from(DELTA_RULE_CHUNK_TOKENS),
            },
            MacroDefinition {
                name: "MIST_DELTA_RULE_COLUMN_PART_ROWS".to_owned(),
                value: i64::from(DELTA_RULE_COLUMN_PART_ROWS),
            },
            MacroDefinition {
                name: "MIST_DELTA_RULE_BLOCK_COLUMNS".to_owned(),
                value: i64::from(DELTA_RULE_BLOCK_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION".to_owned(),
                value: i64::from(DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION),
            },
            MacroDefinition {
                name: "MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS".to_owned(),
                value: i64::from(CONVOLUTION_TOKEN_CHUNK_TOKENS),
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

    fn write_generated_rust_constants(
        &self,
        cuda_toolkit: CudaToolkit,
    ) -> Result<(), KernelBuildScriptError> {
        fs::write(
                    self.out_dir.join("kernels_cuda_toolkit_version.rs"),
                    format!(
                        "CudaVersion {{ major: {}, minor: {} }}",
                        cuda_toolkit.major_version(),
                        cuda_toolkit.minor_version()
                    ),
                )
                .map_err(KernelBuildScriptError::KernelsCudaToolkitVersionNotWritten)
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("projection_tile.rs"),
                    format!(
                        "ProjectionTile {{ rows: {PROJECTION_TILE_ROWS}, warps: {PROJECTION_TILE_WARPS}, columns_per_warp: {PROJECTION_TILE_COLUMNS_PER_WARP}, chunk_input_columns: {PROJECTION_TILE_CHUNK_INPUT_COLUMNS}, vector_load_bytes: {PROJECTION_TILE_VECTOR_LOAD_BYTES}, mma_output_columns_per_warp: {MMA_OUTPUT_COLUMNS_PER_WARP}, mma_k_group_row_bytes: {MMA_K_GROUP_ROW_BYTES}, mma_short_tile_rows: {}, mma_tall_tile_rows: {}, mma_tall_tiles_max_call_rows: {MMA_TALL_TILES_MAX_CALL_ROWS}, mma_row_grid_tile: MmaRowGridTile {{ rows: {}, columns: {}, warps: {} }}, mma_large_row_grid_tile: MmaRowGridTile {{ rows: {}, columns: {}, warps: {} }}, nvfp4_expert_tile_mma_warps: {NVFP4_EXPERT_TILE_MMA_WARPS}, nvfp4_expert_tile_rows: {}, nvfp4_expert_tile_warps_with_staging: {} }}",
                        MMA_ACTIVATION_ROWS_PER_FRAGMENT,
                        MMA_ACTIVATION_ROWS_PER_FRAGMENT.saturating_mul(MMA_TALL_TILE_ROW_FRAGMENTS),
                        MMA_ACTIVATION_ROWS_PER_FRAGMENT
                            .saturating_mul(MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP)
                            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS),
                        MMA_OUTPUT_COLUMNS_PER_WARP
                            .saturating_mul(MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP)
                            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
                        MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS
                            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS)
                            .saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS),
                        MMA_ACTIVATION_ROWS_PER_FRAGMENT
                            .saturating_mul(MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP)
                            .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS),
                        MMA_OUTPUT_COLUMNS_PER_WARP
                            .saturating_mul(MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP)
                            .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
                        MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS
                            .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS)
                            .saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS),
                        MMA_ACTIVATION_ROWS_PER_FRAGMENT.saturating_mul(NVFP4_EXPERT_TILE_ROW_FRAGMENTS),
                        NVFP4_EXPERT_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS)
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
            .and_then(|()| self.write_generated_rust_constants_of_sequence_mixers())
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
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("mma_chain_segment_count.rs"),
                    format!(
                        "NonZeroU32::MIN.saturating_add({})",
                        MMA_CHAIN_SEGMENT_COUNT.saturating_sub(1)
                    ),
                )
                .map_err(KernelBuildScriptError::MmaChainSegmentCountNotWritten)
            })
            .and_then(|()| self.write_generated_rust_constants_of_row_kernels())
            .and_then(|()| {
                fs::write(
                    self.out_dir.join("offline_quantization_kernel_shapes.rs"),
                    format!(
                        "OfflineQuantizationKernelShapes {{ gram_tile_columns: {GRAM_TILE_COLUMNS}, gram_threads_per_block: {}, cholesky_block_columns: {}, cholesky_panel_threads_per_block: {CHOLESKY_PANEL_THREADS_PER_BLOCK}, cholesky_trailing_tile_columns: {CHOLESKY_TRAILING_TILE_COLUMNS}, cholesky_trailing_threads_per_block: {}, gptq_sweep_threads_per_block: {GPTQ_SWEEP_THREADS_PER_BLOCK}, gptq_pending_update_tile_side: {GPTQ_PENDING_UPDATE_TILE_SIDE}, gptq_pending_update_threads_per_block: {} }}",
                        GRAM_THREADS_PER_TILE_SIDE.saturating_mul(GRAM_THREADS_PER_TILE_SIDE),
                        Self::cholesky_block_columns(),
                        CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE
                            .saturating_mul(CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE),
                        GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE
                            .saturating_mul(GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE)
                    ),
                )
                .map_err(KernelBuildScriptError::OfflineQuantizationKernelShapesNotWritten)
            })
    }

    fn write_generated_rust_constants_of_row_kernels(&self) -> Result<(), KernelBuildScriptError> {
        fs::write(
            self.out_dir.join("bf16_elements_per_vector_load.rs"),
            format!(
                "NonZeroU32::MIN.saturating_add({})",
                PROJECTION_TILE_VECTOR_LOAD_BYTES
                    .div_euclid(u16::BITS.div_euclid(u8::BITS))
                    .saturating_sub(1)
            ),
        )
        .map_err(KernelBuildScriptError::Bf16ElementsPerVectorLoadNotWritten)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("add_rms_norm_max_columns_per_thread.rs"),
                format!("{ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD}"),
            )
            .map_err(KernelBuildScriptError::AddRmsNormMaxColumnsPerThreadNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("fp8_e4m3_token_quantization_max_input_vectors_per_thread.rs"),
                format!("{FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD}"),
            )
            .map_err(
                KernelBuildScriptError::Fp8E4m3TokenQuantizationMaxInputVectorsPerThreadNotWritten,
            )
        })
    }

    fn write_generated_rust_constants_of_sequence_mixers(
        &self,
    ) -> Result<(), KernelBuildScriptError> {
        fs::write(
            self.out_dir.join("delta_rule_column_part_rows.rs"),
            format!("{DELTA_RULE_COLUMN_PART_ROWS}"),
        )
        .map_err(KernelBuildScriptError::DeltaRuleColumnPartRowsNotWritten)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_block_columns.rs"),
                format!(
                    "NonZeroU32::MIN.saturating_add({})",
                    DELTA_RULE_BLOCK_COLUMNS.saturating_sub(1)
                ),
            )
            .map_err(KernelBuildScriptError::DeltaRuleBlockColumnsNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("delta_rule_staged_state_max_key_dimension.rs"),
                format!("{DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION}"),
            )
            .map_err(KernelBuildScriptError::DeltaRuleStagedStateMaxKeyDimensionNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("tokens_per_delta_rule_chunk.rs"),
                format!(
                    "NonZeroU32::MIN.saturating_add({})",
                    DELTA_RULE_CHUNK_TOKENS.saturating_sub(1)
                ),
            )
            .map_err(KernelBuildScriptError::DeltaRuleChunkTokensNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("convolution_token_chunk_tokens.rs"),
                format!("{CONVOLUTION_TOKEN_CHUNK_TOKENS}"),
            )
            .map_err(KernelBuildScriptError::ConvolutionTokenChunkTokensNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("attention_tiling.rs"),
                format!(
                    "AttentionTiling {{ key_split_keys: NonZeroU32::MIN.saturating_add({}), query_tile_max_tokens: {ATTENTION_QUERY_TILE_MAX_TOKENS}, max_head_dimension: {ATTENTION_MAX_HEAD_DIMENSION}, warps: {ATTENTION_WARPS}, mma_rows: {ATTENTION_MMA_ROWS}, mma_columns: {ATTENTION_MMA_COLUMNS} }}",
                    ATTENTION_KEY_SPLIT_KEYS.saturating_sub(1),
                ),
            )
            .map_err(KernelBuildScriptError::AttentionTilingNotWritten)
        })
    }
}
