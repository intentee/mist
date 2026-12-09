use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_projection_tile_shapes::constants::MMA_ACTIVATION_ROWS_PER_FRAGMENT;
use mist_cuda_projection_tile_shapes::constants::MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_cuda_projection_tile_shapes::constants::MMA_K_GROUP_ROW_BYTES;
use mist_cuda_projection_tile_shapes::constants::MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS;
use mist_cuda_projection_tile_shapes::constants::MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS;
use mist_cuda_projection_tile_shapes::constants::MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS;
use mist_cuda_projection_tile_shapes::constants::MMA_OUTPUT_COLUMNS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_STAGING_WARPS;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_TMA_STAGING_WARPS;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS;
use mist_cuda_projection_tile_shapes::constants::MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES;
use mist_cuda_projection_tile_shapes::constants::MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH;
use mist_cuda_projection_tile_shapes::constants::MMA_TALL_TILE_ROW_FRAGMENTS;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE_CHUNK_INPUT_COLUMNS;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE_COLUMNS_PER_WARP;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE_ROWS;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE_WARPS;

/// The device headers of the projection tile, which the projection and mixture-of-experts kernel families include.
pub const PROJECTION_TILE_HEADERS_DIRECTORY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/headers");
/// The tile shapes of `mist_cuda_projection_tile_shapes` as the macros the headers are compiled with.
pub const PROJECTION_TILE_MACRO_DEFINITIONS: [MacroDefinition; 26] = [
    MacroDefinition {
        name: "MIST_MMA_ACTIVATION_ROWS_PER_FRAGMENT",
        value: MMA_ACTIVATION_ROWS_PER_FRAGMENT,
    },
    MacroDefinition {
        name: "MIST_MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS",
        value: MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS,
    },
    MacroDefinition {
        name: "MIST_MMA_CHAIN_SEGMENT_COUNT",
        value: MMA_CHAIN_SEGMENT_COUNT.get(),
    },
    MacroDefinition {
        name: "MIST_MMA_K_GROUP_ROW_BYTES",
        value: MMA_K_GROUP_ROW_BYTES,
    },
    MacroDefinition {
        name: "MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP",
        value: MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP",
        value: MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS",
        value: MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    },
    MacroDefinition {
        name: "MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS",
        value: MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    },
    MacroDefinition {
        name: "MIST_MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS",
        value: MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS,
    },
    MacroDefinition {
        name: "MIST_MMA_OUTPUT_COLUMNS_PER_WARP",
        value: MMA_OUTPUT_COLUMNS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES",
        value: MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP",
        value: MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP",
        value: MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_STAGING_WARPS",
        value: MMA_ROW_GRID_TILE_STAGING_WARPS,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_TMA_STAGING_WARPS",
        value: MMA_ROW_GRID_TILE_TMA_STAGING_WARPS,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS",
        value: MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    },
    MacroDefinition {
        name: "MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS",
        value: MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    },
    MacroDefinition {
        name: "MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES",
        value: MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES,
    },
    MacroDefinition {
        name: "MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH",
        value: MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH,
    },
    MacroDefinition {
        name: "MIST_MMA_TALL_TILE_ROW_FRAGMENTS",
        value: MMA_TALL_TILE_ROW_FRAGMENTS,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP",
        value: PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS",
        value: PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_TILE_CHUNK_INPUT_COLUMNS",
        value: PROJECTION_TILE_CHUNK_INPUT_COLUMNS,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_TILE_COLUMNS_PER_WARP",
        value: PROJECTION_TILE_COLUMNS_PER_WARP,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_TILE_ROWS",
        value: PROJECTION_TILE_ROWS,
    },
    MacroDefinition {
        name: "MIST_PROJECTION_TILE_WARPS",
        value: PROJECTION_TILE_WARPS,
    },
];
