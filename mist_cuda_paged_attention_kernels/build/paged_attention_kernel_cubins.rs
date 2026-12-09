use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;

use crate::paged_attention_kernel_build_script_error::PagedAttentionKernelBuildScriptError;

/// Keys of one attention key tile, folded at absolute positions, as chosen with tensor-core attention (commit `9c56d4f`; TODO.md, "keys are folded in 64-key tiles at absolute positions").
const ATTENTION_KEY_TILE_KEYS: u32 = 64;
/// Keys of one attention key split: 512 cost 1% of prefill against 256 for half its workspace, and 1,024 was slower (TODO.md, "Split size sweep on the 0.8B").
const ATTENTION_KEY_SPLIT_KEYS: u32 = 512;
/// The most tokens of one attention query tile, cut at positions that are multiples of 16 so a tile never spans two key tiles (commit `9c56d4f`; TODO.md, "cuts a segment where positions are multiples of 16").
const ATTENTION_QUERY_TILE_MAX_TOKENS: u32 = 16;
/// The largest head dimension attention holds, the catalogue's largest (TODO.md, "head dimensions up to 256, the catalogue's largest").
const ATTENTION_MAX_HEAD_DIMENSION: u32 = 256;
/// Warps of one attention block, as chosen with tensor-core attention (commit `9c56d4f`; TODO.md, "A block of 4 warps attends a row block of up to 16 rows").
const ATTENTION_WARPS: u32 = 4;
/// Query row blocks of a paired attention thread block, which attends both over each staged key and value tile; a BF16 cache's rounds with a multi-token query tile use it: 272 against 355 µs per call for one row block on the 0.8B's 1,856-token prefill step, while an FP8 cache keeps one, a pair measuring 823 against 772 µs on the 27B (TODO.md, "Attention row-block pairs").
const ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK: u32 = 2;
/// Rows of one attention MMA: the M extent of `SM80_16x8x16_F32BF16BF16F32_TN` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
const ATTENTION_MMA_ROWS: u32 = 16;
/// Columns of one attention MMA: the N extent of `SM80_16x8x16_F32BF16BF16F32_TN` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
const ATTENTION_MMA_COLUMNS: u32 = 8;
const KERNEL_NAMES: [&str; 8] = [
    "attend_heads_over_bf16_kv_cells",
    "attend_heads_over_bf16_kv_cells_in_row_block_pairs",
    "attend_heads_over_fp8_e4m3_kv_cells",
    "derive_rotary_cosines_and_sines",
    "normalize_and_rotate_attention_heads",
    "sigmoid_gate_elements",
    "write_bf16_kv_cells",
    "write_fp8_e4m3_kv_cells",
];

pub struct PagedAttentionKernelCubins {
    out_dir: PathBuf,
}

impl PagedAttentionKernelCubins {
    pub fn of_out_dir() -> Result<Self, PagedAttentionKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(PagedAttentionKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), PagedAttentionKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            system_include_directories: vec![PathBuf::from(VENDORED_CUTLASS_INCLUDE_DIRECTORY)],
            macro_definitions: vec![
                MacroDefinition {
                    name: "MIST_MAX_THREADS_PER_BLOCK".to_owned(),
                    value: i64::from(MAX_THREADS_PER_BLOCK),
                },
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
                name: "MIST_ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK".to_owned(),
                value: i64::from(ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_MMA_ROWS".to_owned(),
                value: i64::from(ATTENTION_MMA_ROWS),
            },
            MacroDefinition {
                name: "MIST_ATTENTION_MMA_COLUMNS".to_owned(),
                value: i64::from(ATTENTION_MMA_COLUMNS),
            },
            ],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(PagedAttentionKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("attention_tiling.rs"),
                format!(
                    "AttentionTiling {{ key_split_keys: NonZeroU32::MIN.saturating_add({}), query_tile_max_tokens: {ATTENTION_QUERY_TILE_MAX_TOKENS}, max_head_dimension: {ATTENTION_MAX_HEAD_DIMENSION}, warps: {ATTENTION_WARPS}, mma_rows: {ATTENTION_MMA_ROWS}, mma_columns: {ATTENTION_MMA_COLUMNS}, row_blocks_per_paired_thread_block: NonZeroU32::MIN.saturating_add({}) }}",
                    ATTENTION_KEY_SPLIT_KEYS.saturating_sub(1),
                    ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK.saturating_sub(1),
                ),
            )
            .map_err(PagedAttentionKernelBuildScriptError::AttentionTilingNotWritten)
        })
    }
}
