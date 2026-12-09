use std::num::NonZeroU32;

#[cfg(feature = "cuda")]
use crate::mma_row_grid_tile::MmaRowGridTile;
#[cfg(feature = "cuda")]
use crate::projection_tile::ProjectionTile;

#[cfg(feature = "cuda")]
const LARGE_ROW_GRID_TILE_ROWS: u32 = MMA_ACTIVATION_ROWS_PER_FRAGMENT
    .saturating_mul(MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP)
    .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS);
#[cfg(feature = "cuda")]
const LARGE_ROW_GRID_TILE_COLUMNS: u32 = MMA_OUTPUT_COLUMNS_PER_WARP
    .saturating_mul(MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP)
    .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS);
#[cfg(feature = "cuda")]
const LARGE_ROW_GRID_TILE_MMA_WARPS: u32 = MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS
    .saturating_mul(MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS);
/// Token rows of one CUDA-core projection row tile: 8-row tiles of 4 warps × 8 columns measured 3.1× faster than one row per block, and 16-row tiles won only from 512 rows.
pub const PROJECTION_TILE_ROWS: u32 = 8;
/// Warps of one CUDA-core projection row tile, side by side along its output columns: tiles of 8 rows × 32 columns measured 3.1× faster than one row per block, and 16 × 16 and 16 × 32 tiles slower at 12–16 requests.
pub const PROJECTION_TILE_WARPS: u32 = 4;
/// Output columns of each row-tile warp: 4 columns per warp measured slower than 8 from 32 requests.
pub const PROJECTION_TILE_COLUMNS_PER_WARP: u32 = 8;
/// Input columns of one staged row-tile chunk: 128-column chunks keep every row-tile kernel within the 48 KiB of static shared memory, two 256-column chunks measured the same and four 64-column chunks slower.
pub const PROJECTION_TILE_CHUNK_INPUT_COLUMNS: u32 = 128;
/// Output columns of one MMA fragment: the M extent, held by the weight operand A, of the instructions the tiles run, `SM80_16x8x16_F32BF16BF16F32_TN`, `SM120_16x8x32_TN` and `SM120_16x8x64_TN_VS` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
pub const MMA_OUTPUT_COLUMNS_PER_WARP: u32 = 16;
/// Activation rows of one MMA fragment: the N extent, held by the input operand B, of `SM80_16x8x16_F32BF16BF16F32_TN`, `SM120_16x8x32_TN` and `SM120_16x8x64_TN_VS` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
pub const MMA_ACTIVATION_ROWS_PER_FRAGMENT: u32 = 8;
/// Bytes of one row of a k group, the K extent of one MMA instruction: 16 BF16, 32 FP8 or 64 E2M1 elements (`Shape_MNK` 16 × 8 × 16, 16 × 8 × 32 and 16 × 8 × 64 in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp` and `mma_traits_sm120.hpp`).
pub const MMA_K_GROUP_ROW_BYTES: u32 = 32;
/// Canonical chain segments of every projection output: 2, 4 and 16 segments measured slower than 8, 4 trading −3–6% at one request for +1.3% at 64.
pub const MMA_CHAIN_SEGMENT_COUNT: NonZeroU32 = NonZeroU32::MIN.saturating_add(7);
/// K groups a tall-tile warp loads per batch: prefetch depth 4 measured fastest against 2, 6, 8 and 16, and a batch of 2 lost 16–30%.
pub const MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH: u32 = 4;
/// Input bytes per row of one staged short-tile chunk: 64-byte chunks and 256-byte chunks both measured slower.
pub const MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
/// Row fragments of one tall-tile block, 32 rows: faster than 64-row blocks at 16 to 64 concurrent requests on the 0.8B, and than 16-row blocks at 64 on the 0.8B and 35B.
pub const MMA_TALL_TILE_ROW_FRAGMENTS: u32 = 4;
/// Row fragments per warp of the 64 × 64 row-grid tile: 2 × 4 warps of 4 row fragments gave the 0.8B 10,704 output tok/s at 64 requests against 10,599 for 1 × 4 warps of 8 and 10,415 for 1 × 8 warps.
pub const MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 4;
/// Column fragments per warp of the 64 × 64 row-grid tile that BF16 keeps below the large-call thresholds: 128 × 128 BF16 tiles lost there.
pub const MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 1;
/// Warps along the rows of the 64 × 64 row-grid tile, 2 of the 2 × 4 warps that measured fastest.
pub const MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
/// Warps along the output columns of the 64 × 64 row-grid tile, measured fastest against 2 × 2 warps.
pub const MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
/// Row fragments per warp of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile, 2 × 4 warps of 8 row × 2 column fragments: half the L2 traffic per FLOP of the 64 × 64 tile and 16 independent MMA chains per warp.
pub const MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP: u32 = 8;
/// Column fragments per warp of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile, whose shape the row fragments state.
pub const MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP: u32 = 2;
/// Warps along the rows of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile, whose shape the row fragments state.
pub const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS: u32 = 2;
/// Warps along the output columns of the 128 × 128 FP8, NVFP4 and large-call BF16 row-grid tile, whose shape the row fragments state.
pub const MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS: u32 = 4;
/// Input bytes per staged row of one row-grid chunk: 256-byte chunks measured slower, and a staged row of exactly 128 bytes, its 16-byte vectors XOR-swizzled by row instead of padded, keeps `ldmatrix` free of bank conflicts.
pub const MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES: u32 = 128;
/// Chunk buffers of the BF16 and FP8 row-grid tiles: the most that fit the 99 KiB of shared memory per block for the FP8 128 × 128 tile.
pub const MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 3;
/// Warps of a row-grid block that only stage chunks: one warp issuing every copy held back the row-grid tiles; the 27B's 768-token prefill step measured 105.1 / 99.8 / 99.5 / 100.3 ms with 1 / 2 / 3 / 4 staging warps, the last three within 0.8% while one run's steps spread about 5%, so the fewest.
pub const MMA_ROW_GRID_TILE_STAGING_WARPS: u32 = 2;
/// Warps of a row-grid block staged by tensor maps that do no MMA: one warpgroup whose first thread issues every copy, the unit `setmaxnreg` moves registers between (PTX ISA 9.2, "setmaxnreg"), as the vendored CUTLASS v4.8.1 SM120 kernel loads with one (`NumLoadWarpGroups` in `cutlass/gemm/kernel/sm120_gemm_tma_warpspecialized_cooperative_asymmetric_dma.hpp`); the 27B's NVFP4 gate/up and down calls measured 767 / 366 µs with one MMA thread copying, 748 / 360 µs with the warpgroup, and 820 / 377 µs with one copying warp, at which ptxas capped the block at 168 registers and spilled.
pub const MMA_ROW_GRID_TILE_TMA_STAGING_WARPS: u32 = 4;
/// Chunk buffers of the NVFP4 row-grid tile: a third would pass the 99 KiB of shared memory per block with the block scales.
pub const MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS: u32 = 2;
/// Rows a rows-kernel warp projects from one weight fetch: 8-row groups measured slower at one request.
pub const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: u32 = 4;
/// Unpacked chunks a rows kernel fetches ahead: prefetch depth was measured per format, 4 for unpacked rows and 8 for NVFP4 rows.
pub const PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS: u32 = 4;
/// The tiles these constants shape.
#[cfg(feature = "cuda")]
pub const PROJECTION_TILE: ProjectionTile = ProjectionTile {
    rows: PROJECTION_TILE_ROWS,
    warps: PROJECTION_TILE_WARPS,
    columns_per_warp: PROJECTION_TILE_COLUMNS_PER_WARP,
    chunk_input_columns: PROJECTION_TILE_CHUNK_INPUT_COLUMNS,
    mma_output_columns_per_warp: MMA_OUTPUT_COLUMNS_PER_WARP,
    mma_k_group_row_bytes: MMA_K_GROUP_ROW_BYTES,
    mma_short_tile_rows: MMA_ACTIVATION_ROWS_PER_FRAGMENT,
    mma_tall_tile_rows: MMA_ACTIVATION_ROWS_PER_FRAGMENT
        .saturating_mul(MMA_TALL_TILE_ROW_FRAGMENTS),
    mma_row_grid_tile: MmaRowGridTile {
        rows: MMA_ACTIVATION_ROWS_PER_FRAGMENT
            .saturating_mul(MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP)
            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS),
        columns: MMA_OUTPUT_COLUMNS_PER_WARP
            .saturating_mul(MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP)
            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS),
        warps: MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS
            .saturating_mul(MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS)
            .saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS),
    },
    mma_large_row_grid_tile: MmaRowGridTile {
        rows: LARGE_ROW_GRID_TILE_ROWS,
        columns: LARGE_ROW_GRID_TILE_COLUMNS,
        warps: LARGE_ROW_GRID_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS),
    },
    mma_large_row_grid_tile_staged_by_tma: MmaRowGridTile {
        rows: LARGE_ROW_GRID_TILE_ROWS,
        columns: LARGE_ROW_GRID_TILE_COLUMNS,
        warps: LARGE_ROW_GRID_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_TMA_STAGING_WARPS),
    },
    mma_row_grid_chunk_input_column_bytes: MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
};
