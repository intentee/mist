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

/// Token rows of one CUDA-core projection row tile: 8-row tiles of 4 warps × 8 columns measured 3.1× faster than one row per block, and 16-row tiles won only from 512 rows (TODO.md, "tile of 8 rows × 32 columns, 4 warps of 8 columns each").
const PROJECTION_TILE_ROWS: u32 = 8;
/// Warps of one CUDA-core projection row tile, side by side along its output columns (TODO.md, "tile of 8 rows × 32 columns, 4 warps of 8 columns each"; "Tile shapes 16×16 and 16×32 measured worse").
const PROJECTION_TILE_WARPS: u32 = 4;
/// Output columns of each row-tile warp: 4 columns per warp measured slower than 8 from 32 requests (TODO.md, "tile of 8 rows × 32 columns, 4 warps of 8 columns each" and "Tile 8 rows × 16 columns (4 warps × 4 columns) measured, not kept").
const PROJECTION_TILE_COLUMNS_PER_WARP: u32 = 8;
/// Input columns of one staged row-tile chunk: 128-column chunks keep every row-tile kernel within the 48 KiB of static shared memory, two 256-column chunks measured the same and four 64-column chunks slower (commit `491b1c4`; TODO.md, "Two 128-column chunks fit every row-tile kernel").
const PROJECTION_TILE_CHUNK_INPUT_COLUMNS: u32 = 128;
/// Bytes of one vector load, a `uint4`: scalar staging measured 2–5× slower than 16-byte vector loads (commit `025dd4c`; TODO.md, "256-column chunks staged with 16-byte vector loads").
const PROJECTION_TILE_VECTOR_LOAD_BYTES: u32 = 16;
/// Output columns of one MMA fragment: the M extent, held by the weight operand A, of the instructions the tiles run, `SM80_16x8x16_F32BF16BF16F32_TN`, `SM120_16x8x32_TN` and `SM120_16x8x64_TN_VS` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
const MMA_OUTPUT_COLUMNS_PER_WARP: u32 = 16;
/// Activation rows of one MMA fragment: the N extent, held by the input operand B, of `SM80_16x8x16_F32BF16BF16F32_TN`, `SM120_16x8x32_TN` and `SM120_16x8x64_TN_VS` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
const MMA_ACTIVATION_ROWS_PER_FRAGMENT: u32 = 8;
/// Bytes of one row of a k group, the K extent of one MMA instruction: 16 BF16, 32 FP8 or 64 E2M1 elements (`Shape_MNK` 16 × 8 × 16, 16 × 8 × 32 and 16 × 8 × 64 in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
const MMA_K_GROUP_ROW_BYTES: u32 = 32;
/// Canonical chain segments of every projection output: 2, 4 and 16 segments measured slower than 8, 4 trading −3–6% at one request for +1.3% at 64 (TODO.md, "segments 2 / 4 / 8 / 16 with register loads" and "4 or 16 canonical chain segments instead of 8").
const MMA_CHAIN_SEGMENT_COUNT: u32 = 8;
/// The most columns one add-and-RMS-norm thread holds: the widest catalogued hidden row, the 27B's 5,120 columns, over a 1,024-thread block (TODO.md, "Register-resident norms": "5: the widest catalogued hidden row is the 27B's 5,120, at 1,024 threads").
const ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD: u32 = 5;
/// The most 16-byte input vectors one FP8 token-quantization thread holds: the 27B's 17,408-column MLP rows are 2,176 vectors over a 1,024-thread block (TODO.md, "Coefficient prefetch and vector FP8 quantization").
const FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD: u32 = 3;
/// K groups a tall-tile warp loads per batch: prefetch depth 4 measured fastest against 2, 6, 8 and 16, and a batch of 2 lost 16–30% (TODO.md, "prefetch depth 2 / 4 / 6 / 8 / 16 at 8 segments" and "Tall-tile register batch of 2 k groups").
const MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH: u32 = 4;
/// Input bytes per row of one staged short-tile chunk: 64-byte chunks and 256-byte chunks both measured slower (TODO.md, "Short-tile chunks of 64 bytes instead of 128" and "256-byte short-tile chunks lost 1–6%").
const MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
/// Row fragments of one tall-tile block, 32 rows: faster than 64-row blocks at 16 to 64 concurrent requests on the 0.8B, and than 16-row blocks at 64 on the 0.8B and 35B (TODO.md, "Tall tiles of 32 rows" and "16-row coalesced tall blocks").
const MMA_TALL_TILE_ROW_FRAGMENTS: u32 = 4;
/// The most rows a linear or FP8 projection call runs on tall tiles: row-grid tiles from 33 rows lost 17% at 64 concurrent requests on the 0.8B (TODO.md, "32-row tall, crossover 64" and "Row-grid tiles from 33 rows for the linear family").
const MMA_TALL_TILES_MAX_CALL_ROWS: u32 = 64;
/// Row fragments per warp of the 64 × 64 row-grid tile (TODO.md, "Row-grid tiles of 64 rows × 64 output columns, as 2 × 4 warps", against "1 × 4 warps of 8 row fragments").
const MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 4;
/// Column fragments per warp of the 64 × 64 row-grid tile that BF16 keeps below the large-call thresholds: 128 × 128 BF16 tiles lost there (TODO.md, "BF16 row-grid tiles of 128 × 128 (the FP8/NVFP4 shape) instead of 64 × 64" and "BF16 row grids staged by tensor maps").
const MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 1;
/// Warps along the rows of the 64 × 64 row-grid tile (TODO.md, "Row-grid tiles of 64 rows × 64 output columns, as 2 × 4 warps").
const MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
/// Warps along the output columns of the 64 × 64 row-grid tile, measured fastest against 2 × 2 warps (TODO.md, "Row-grid tiles of 64 rows × 64 output columns, as 2 × 4 warps").
const MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
/// Row fragments per warp of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile (TODO.md, "128 × 128 tiles of 2 × 4 warps of 8 row fragments × 2 column fragments").
const MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 8;
/// Column fragments per warp of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile (TODO.md, "128 × 128 tiles of 2 × 4 warps of 8 row fragments × 2 column fragments").
const MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 2;
/// Warps along the rows of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile (TODO.md, "128 × 128 tiles of 2 × 4 warps of 8 row fragments × 2 column fragments").
const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
/// Warps along the output columns of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile (TODO.md, "128 × 128 tiles of 2 × 4 warps of 8 row fragments × 2 column fragments").
const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
/// Input bytes per staged row of one row-grid chunk: 256-byte chunks measured slower (TODO.md, "256-byte chunks"), and staged rows are exactly 128 bytes (commit `bf142ea`; TODO.md, "Staged rows are exactly 128 bytes").
const MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
/// Chunk buffers of the BF16 and FP8 row-grid tiles: the most that fit the 99 KiB of shared memory per block for the FP8 128 × 128 tile (TODO.md, "Buffers: 3 for the BF16 and FP8 tiles").
const MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 3;
/// Warps of a row-grid block that only stage chunks: one warp issuing every copy held back the row-grid tiles; the 27B's 768-token prefill step measured 105.1 / 99.8 / 99.5 / 100.3 ms with 1 / 2 / 3 / 4 staging warps, the last three within 0.8% while one run's steps spread about 5%, so the fewest (TODO.md, "Row-grid tiles staged by two warps").
const MMA_ROW_GRID_TILE_STAGING_WARPS: u32 = 2;
/// Warps of a row-grid block staged by tensor maps that do no MMA: one warpgroup whose first thread issues every copy, the unit `setmaxnreg` moves registers between (PTX ISA 9.2, "setmaxnreg"), as the vendored CUTLASS v4.8.1 SM120 kernel loads with one (`NumLoadWarpGroups` in `cutlass/gemm/kernel/sm120_gemm_tma_warpspecialized_cooperative_asymmetric_dma.hpp`); the 27B's NVFP4 gate/up and down calls measured 767 / 366 µs with one MMA thread copying, 748 / 360 µs with the warpgroup, and 820 / 377 µs with one copying warp, at which ptxas capped the block at 168 registers and spilled (TODO.md, "a fourth of the block's warps as a copying warpgroup").
const MMA_ROW_GRID_TILE_TMA_STAGING_WARPS: u32 = 4;
/// Chunk buffers of the NVFP4 row-grid tile: a third would pass the 99 KiB of shared memory per block with the block scales (TODO.md, "2 for the NVFP4 tile").
const MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 2;
/// MMA warps of one NVFP4 expert tile: 8 measured fastest at 64 concurrent requests against 2, 4 and 16 (TODO.md, "warps per block 2 / 4 / 8 / 16").
const NVFP4_EXPERT_TILE_MMA_WARPS: u32 = 8;
/// Row fragments of one NVFP4 expert tile, 32 rows: 35B prefill p50 291 ms against 313 and 301 ms for 1 and 2 fragments (TODO.md, "NVFP4 expert tiles hold up to 32 rows").
const NVFP4_EXPERT_TILE_ROW_FRAGMENTS: u32 = 4;
/// Chunk buffers of one NVFP4 expert tile: three leave one block per SM and measured slower (TODO.md, "Buffers: 2 (`NVFP4_EXPERT_TILE_CHUNK_BUFFERS`)").
const NVFP4_EXPERT_TILE_CHUNK_BUFFERS: u32 = 2;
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
/// Output segments of a split-output projection: the four pieces of a fused input projection, a delta-net layer's q|k|v, z, beta and decay (commit `6b9d801`) or a gated attention layer's queries, gates, keys and values (TODO.md, "one split-output projection with four output segments").
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;
/// Rows a rows-kernel warp projects from one weight fetch: 8-row groups measured slower at one request (TODO.md, "rows kernels project row groups of 4 per warp" and "8-row groups in the one-row kernels").
const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: u32 = 4;
/// Unpacked chunks a rows kernel fetches ahead, measured per format (commit `528c3a0`, "fetch 8 NVFP4 or 4 unpacked chunks ahead"; TODO.md, "per-format chunk prefetch with a halving cascade (NVFP4 8, unpacked 4)").
const PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS: u32 = 4;
/// The most threads of one thread block: `max_threads_per_block` = 1024 of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `__common_arch_traits`).
const MAX_THREADS_PER_BLOCK: u32 = 1_024;
/// Shared memory of one multiprocessor: `max_shared_memory_per_multiprocessor` = 100 KiB of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `arch_traits<arch_id::sm_120>`), as the RTX 5090 reports.
const SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR: u32 = 102_400;
/// Shared memory the driver reserves for each block: `reserved_shared_memory_per_block` = 1,024 of the same traits for compute capability 8.0 and later (`__common_arch_traits`), as the RTX 5090 reports.
const RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK: u32 = 1_024;
/// The most experts the routing and grouping kernels hold: one per thread of a `MAX_THREADS_PER_BLOCK` block and one per bit of a 32-lane warp's 32-bit slot words, as `kernels/mixture_of_experts.cuh` and `kernels/group_expert_assignments.cu` assert.
const MAX_EXPERT_COUNT: u32 = 1_024;
/// The most experts routed per token: one per lane of a 32-thread warp, as `kernels/mixture_of_experts.cuh` asserts.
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

const KERNEL_NAMES: [&str; 73] = [
    "add_rms_norm_and_quantize_fp8_e4m3_rows",
    "add_rms_norm_and_quantize_nvfp4_rows",
    "add_rms_norm_rows",
    "attend_heads_over_bf16_kv_cells",
    "attend_heads_over_fp8_e4m3_kv_cells",
    "combine_expert_outputs",
    "convolve_channels_and_derive_token_gates",
    "derive_delta_rule_inputs_of_one_new_token_per_sequence",
    "derive_rotary_cosines_and_sines",
    "f32_affine_row_tiles",
    "f32_affine_rows",
    "f32_layer_norm_rows",
    "f32_weight_logit_row_tiles",
    "f32_weight_logit_rows",
    "fp8_e4m3_linear_mma_short_tiles",
    "fp8_e4m3_linear_mma_row_grid_tiles_staged_by_tma",
    "fp8_e4m3_linear_mma_tall_tiles",
    "fp8_e4m3_split_output_linear_mma_short_tiles",
    "fp8_e4m3_split_output_linear_mma_row_grid_tiles_staged_by_tma",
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
    "linear_mma_large_row_grid_tiles_staged_by_tma",
    "split_output_linear_mma_large_row_grid_tiles_staged_by_tma",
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
    "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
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
    "attend_heads_over_bf16_kv_cells_in_row_block_pairs",
    "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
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
            .and_then(|()| self.write_kernel_function_names())
            .and_then(|()| self.write_generated_rust_constants(cuda_toolkit))
    }

    fn all_kernel_macro_definitions() -> Vec<MacroDefinition> {
        [
            Self::attention_macro_definitions(),
            Self::projection_macro_definitions(),
            Self::delta_rule_macro_definitions(),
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
        ]
    }

    fn cholesky_block_columns() -> u32 {
        u32::from(CHOLESKY_BLOCK_COLUMNS.get())
    }

    fn delta_rule_macro_definitions() -> Vec<MacroDefinition> {
        vec![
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
        ]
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
                name: "MIST_MMA_ROW_GRID_TILE_TMA_STAGING_WARPS".to_owned(),
                value: i64::from(MMA_ROW_GRID_TILE_TMA_STAGING_WARPS),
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
        vec![
            MacroDefinition {
                name: "MIST_GRAM_TILE_COLUMNS".to_owned(),
                value: i64::from(GRAM_TILE_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_GRAM_STAGED_ROWS".to_owned(),
                value: i64::from(GRAM_STAGED_ROWS),
            },
            MacroDefinition {
                name: "MIST_GRAM_THREADS_PER_TILE_SIDE".to_owned(),
                value: i64::from(GRAM_THREADS_PER_TILE_SIDE),
            },
            MacroDefinition {
                name: "MIST_CHOLESKY_BLOCK_COLUMNS".to_owned(),
                value: i64::from(Self::cholesky_block_columns()),
            },
            MacroDefinition {
                name: "MIST_CHOLESKY_TRAILING_TILE_COLUMNS".to_owned(),
                value: i64::from(CHOLESKY_TRAILING_TILE_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE".to_owned(),
                value: i64::from(CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_TILE_SIDE".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_TILE_SIDE),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE),
            },
        ]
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
                name: "MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS".to_owned(),
                value: i64::from(CONVOLUTION_TOKEN_CHUNK_TOKENS),
            },
            MacroDefinition {
                name: "MIST_CONVOLUTION_MAX_KERNEL_SIZE".to_owned(),
                value: i64::from(CONVOLUTION_MAX_KERNEL_SIZE),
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
                name: "MIST_SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR".to_owned(),
                value: i64::from(SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR),
            },
            MacroDefinition {
                name: "MIST_RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK".to_owned(),
                value: i64::from(RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK),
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

    fn projection_tile_expression() -> String {
        format!(
            "ProjectionTile {{ rows: {PROJECTION_TILE_ROWS}, warps: {PROJECTION_TILE_WARPS}, columns_per_warp: {PROJECTION_TILE_COLUMNS_PER_WARP}, chunk_input_columns: {PROJECTION_TILE_CHUNK_INPUT_COLUMNS}, vector_load_bytes: {PROJECTION_TILE_VECTOR_LOAD_BYTES}, mma_output_columns_per_warp: {MMA_OUTPUT_COLUMNS_PER_WARP}, mma_k_group_row_bytes: {MMA_K_GROUP_ROW_BYTES}, mma_short_tile_rows: {}, mma_tall_tile_rows: {}, mma_tall_tiles_max_call_rows: {MMA_TALL_TILES_MAX_CALL_ROWS}, mma_row_grid_tile: MmaRowGridTile {{ rows: {}, columns: {}, warps: {} }}, mma_large_row_grid_tile: MmaRowGridTile {{ rows: {}, columns: {}, warps: {} }}, mma_large_row_grid_tile_staged_by_tma: MmaRowGridTile {{ rows: {}, columns: {}, warps: {} }}, mma_row_grid_chunk_input_column_bytes: {MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES}, nvfp4_expert_tile_mma_warps: {NVFP4_EXPERT_TILE_MMA_WARPS}, nvfp4_expert_tile_rows: {}, nvfp4_expert_tile_warps_with_staging: {} }}",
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
            MMA_ACTIVATION_ROWS_PER_FRAGMENT
                .saturating_mul(MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP)
                .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS),
            MMA_OUTPUT_COLUMNS_PER_WARP
                .saturating_mul(MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP)
                .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
            MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS
                .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS)
                .saturating_add(MMA_ROW_GRID_TILE_TMA_STAGING_WARPS),
            MMA_ACTIVATION_ROWS_PER_FRAGMENT.saturating_mul(NVFP4_EXPERT_TILE_ROW_FRAGMENTS),
            NVFP4_EXPERT_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS)
        )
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
                    Self::projection_tile_expression(),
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
            self.out_dir.join("delta_rule_warps_per_tile.rs"),
            format!(
                "NonZeroU32::MIN.saturating_add({})",
                DELTA_RULE_WARPS_PER_TILE.saturating_sub(1)
            ),
        )
        .map_err(KernelBuildScriptError::DeltaRuleWarpsPerTileNotWritten)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_tile_columns.rs"),
                format!(
                    "NonZeroU32::MIN.saturating_add({})",
                    DELTA_RULE_TILE_COLUMNS.saturating_sub(1)
                ),
            )
            .map_err(KernelBuildScriptError::DeltaRuleTileColumnsNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_bf16_per_smallest_staged_copy.rs"),
                format!("{DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY}"),
            )
            .map_err(KernelBuildScriptError::DeltaRuleBf16PerSmallestStagedCopyNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("delta_rule_largest_staged_copy_bytes.rs"),
                format!("{DELTA_RULE_LARGEST_STAGED_COPY_BYTES}"),
            )
            .map_err(KernelBuildScriptError::DeltaRuleLargestStagedCopyBytesNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("delta_rule_value_heads_per_query_key_head_capacity.rs"),
                format!("{DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY}"),
            )
            .map_err(KernelBuildScriptError::DeltaRuleValueHeadsPerQueryKeyHeadCapacityNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir
                    .join("delta_rule_max_key_dimension.rs"),
                format!("{DELTA_RULE_MAX_KEY_DIMENSION}"),
            )
            .map_err(KernelBuildScriptError::DeltaRuleMaxKeyDimensionNotWritten)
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
                self.out_dir.join("convolution_max_kernel_size.rs"),
                format!("{CONVOLUTION_MAX_KERNEL_SIZE}"),
            )
            .map_err(KernelBuildScriptError::ConvolutionMaxKernelSizeNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("attention_tiling.rs"),
                format!(
                    "AttentionTiling {{ key_split_keys: NonZeroU32::MIN.saturating_add({}), query_tile_max_tokens: {ATTENTION_QUERY_TILE_MAX_TOKENS}, max_head_dimension: {ATTENTION_MAX_HEAD_DIMENSION}, warps: {ATTENTION_WARPS}, mma_rows: {ATTENTION_MMA_ROWS}, mma_columns: {ATTENTION_MMA_COLUMNS}, row_blocks_per_paired_thread_block: NonZeroU32::MIN.saturating_add({}) }}",
                    ATTENTION_KEY_SPLIT_KEYS.saturating_sub(1),
                    ATTENTION_ROW_BLOCKS_PER_PAIRED_THREAD_BLOCK.saturating_sub(1),
                ),
            )
            .map_err(KernelBuildScriptError::AttentionTilingNotWritten)
        })
    }

    fn write_kernel_function_names(&self) -> Result<(), KernelBuildScriptError> {
        fs::write(
            self.out_dir.join("kernel_function_names.rs"),
            format!(
                "macro_rules! kernel_function_name {{\n{}}}\n",
                KERNEL_NAMES
                    .iter()
                    .map(|kernel_name| {
                        [
                            "    (\"",
                            kernel_name,
                            "\") => { c\"",
                            kernel_name,
                            "\" };\n",
                        ]
                        .concat()
                    })
                    .collect::<String>()
            ),
        )
        .map_err(KernelBuildScriptError::KernelFunctionNamesNotWritten)
    }
}
