use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;

use crate::gated_delta_rule_kernel_build_script_error::GatedDeltaRuleKernelBuildScriptError;

/// Tokens of one delta-rule chunk, the K of the BF16 `mma.sync.m16n8k16` its delta (T·R), output and state-update products run: 131–237 µs per 2,048-token call against 188–237 µs at 8 tokens, which leave the residual weights half a K step (TODO.md, "Tensor-core delta rule at 16-token chunks").
const DELTA_RULE_CHUNK_TOKENS: u32 = 16;
/// Warps sharing one 16-column tile of a delta-rule head, each holding half of its keys: 162 / 168 / 237 µs per 2,048-token call (0.8B / 35B / 27B) and 71 / 125 / 183 µs for eight 256-token sequences, against 236–296 µs single-sequence for one or four (TODO.md, "Tensor-core delta rule at 16-token chunks").
const DELTA_RULE_WARPS_PER_TILE: u32 = 2;
/// State columns of one delta-rule tile, the M of the BF16 `mma.sync.m16n8k16` its products run (`SM80_16x8x16_F32BF16BF16F32_TN`, vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp`).
const DELTA_RULE_TILE_COLUMNS: u32 = 16;
/// BF16 values of the smallest copy the delta-rule kernels stage rows with: 8 bytes, the larger `cp.async` size below 16 bytes (PTX ISA 9.2, "cp.async": cp-size 4, 8 or 16) and the 4 BF16 one step of a coefficient-kernel row dot reads per operand, so key and value rows need only be multiples of 4.
const DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY: u32 = 4;
/// Bytes of the largest copy the delta-rule kernels stage rows with: 16, the largest `cp.async` size (PTX ISA 9.2, "cp.async": cp-size 4, 8 or 16), whose source must start on a 16-byte boundary.
const DELTA_RULE_LARGEST_STAGED_COPY_BYTES: u32 = 16;
/// Value heads one query-key head of a delta rule may group, the chunk-coefficient kernels' staging slots: the catalogue's largest group, Qwen3.8-27B's 48 value heads over 16 query-key heads (`mist_model_variant_qwen3_8_27b`).
const DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY: u32 = 3;
/// The largest key dimension of a delta-rule head, the catalogue's largest (commit `bd89cdf`; TODO.md, "the staged maximum of 128, the catalogue's largest"): every staged key and query row holds this many keys, and the warps of a tile hold its state between them.
const DELTA_RULE_MAX_KEY_DIMENSION: u32 = 128;
/// Tokens of one convolution chunk: 32 and 64 measured equal and 128 slower, and 64 launches fewer empty blocks (TODO.md, "Chunk sweep: 32 / 64 / 128 tokens").
const CONVOLUTION_TOKEN_CHUNK_TOKENS: u32 = 64;
/// The longest convolution kernel a channel thread holds in registers: the catalogue's longest, 4 taps, which every linear-attention variant declares (`mist_model_variant_qwen3_5_0_8b`, `mist_model_variant_qwen3_6_35b_a3b`, `mist_model_variant_qwen3_8_27b`, `mist_model_variant_clef_flash`).
const CONVOLUTION_MAX_KERNEL_SIZE: u32 = 4;
const KERNEL_NAMES: [&str; 5] = [
    "convolve_channels_and_derive_token_gates",
    "derive_delta_rule_inputs_of_one_new_token_per_sequence",
    "gated_delta_rule_heads",
    "gated_delta_rule_heads_of_one_new_token_per_sequence",
    "normalize_delta_rule_heads_and_derive_chunk_coefficients",
];

pub struct GatedDeltaRuleKernelCubins {
    out_dir: PathBuf,
}

impl GatedDeltaRuleKernelCubins {
    pub fn of_out_dir() -> Result<Self, GatedDeltaRuleKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(GatedDeltaRuleKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), GatedDeltaRuleKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            system_include_directories: vec![PathBuf::from(VENDORED_CUTLASS_INCLUDE_DIRECTORY)],
            macro_definitions: vec![
                MacroDefinition {
                    name: "MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS".to_owned(),
                    value: i64::from(CONVOLUTION_TOKEN_CHUNK_TOKENS),
                },
                MacroDefinition {
                    name: "MIST_CONVOLUTION_MAX_KERNEL_SIZE".to_owned(),
                    value: i64::from(CONVOLUTION_MAX_KERNEL_SIZE),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_CHUNK_TOKENS".to_owned(),
                    value: i64::from(DELTA_RULE_CHUNK_TOKENS),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_WARPS_PER_TILE".to_owned(),
                    value: i64::from(DELTA_RULE_WARPS_PER_TILE),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_TILE_COLUMNS".to_owned(),
                    value: i64::from(DELTA_RULE_TILE_COLUMNS),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY".to_owned(),
                    value: i64::from(DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_LARGEST_STAGED_COPY_BYTES".to_owned(),
                    value: i64::from(DELTA_RULE_LARGEST_STAGED_COPY_BYTES),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY".to_owned(),
                    value: i64::from(DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY),
                },
                MacroDefinition {
                    name: "MIST_DELTA_RULE_MAX_KEY_DIMENSION".to_owned(),
                    value: i64::from(DELTA_RULE_MAX_KEY_DIMENSION),
                },
            ],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(GatedDeltaRuleKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| self.write_generated_rust_constants())
    }

    fn write_generated_rust_constants(&self) -> Result<(), GatedDeltaRuleKernelBuildScriptError> {
        fs::write(
            self.out_dir.join("delta_rule_warps_per_tile.rs"),
            format!(
                "NonZeroU32::MIN.saturating_add({})",
                DELTA_RULE_WARPS_PER_TILE.saturating_sub(1)
            ),
        )
        .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleWarpsPerTileNotWritten)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_tile_columns.rs"),
                format!(
                    "NonZeroU32::MIN.saturating_add({})",
                    DELTA_RULE_TILE_COLUMNS.saturating_sub(1)
                ),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleTileColumnsNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("delta_rule_bf16_per_smallest_staged_copy.rs"),
                format!("{DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleBf16PerSmallestStagedCopyNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_largest_staged_copy_bytes.rs"),
                format!("{DELTA_RULE_LARGEST_STAGED_COPY_BYTES}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleLargestStagedCopyBytesNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("delta_rule_value_heads_per_query_key_head_capacity.rs"),
                format!("{DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleValueHeadsPerQueryKeyHeadCapacityNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_max_key_dimension.rs"),
                format!("{DELTA_RULE_MAX_KEY_DIMENSION}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleMaxKeyDimensionNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("tokens_per_delta_rule_chunk.rs"),
                format!(
                    "NonZeroU32::MIN.saturating_add({})",
                    DELTA_RULE_CHUNK_TOKENS.saturating_sub(1)
                ),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::DeltaRuleChunkTokensNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("convolution_token_chunk_tokens.rs"),
                format!("{CONVOLUTION_TOKEN_CHUNK_TOKENS}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::ConvolutionTokenChunkTokensNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("convolution_max_kernel_size.rs"),
                format!("{CONVOLUTION_MAX_KERNEL_SIZE}"),
            )
            .map_err(GatedDeltaRuleKernelBuildScriptError::ConvolutionMaxKernelSizeNotWritten)
        })
    }
}
