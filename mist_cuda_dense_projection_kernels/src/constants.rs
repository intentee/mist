use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernel_selector::DenseProjectionKernelSelector;
use crate::dense_projection_kind::DenseProjectionKind;
use crate::fp8_e4m3_split_output_buffer_names::Fp8E4m3SplitOutputBufferNames;
use crate::mma_large_call_row_grid_tiles::MmaLargeCallRowGridTiles;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;

/// The fewest rows of a BF16 linear or split-output call on the 128 × 128 tiles staged by tensor maps: the 35B's q|k|v|z and output projections took 271 / 112 µs per call on 64 × 64 tiles against 265 / 95 on them at 1,024 rows, but 140 / 58 against 158 / 94 at 512.
const BF16_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS: u32 = 1_024;
/// The fewest input columns of a BF16 call on those tiles: at 2,048 rows the 0.8B's split output and gate/up (1,024 input columns) took 182 / 156 µs on 64 × 64 tiles against 203 / 159 on them, the 35B's q|k|v|z and output projections (2,048 and 4,096) 555 / 199 against 521 / 190 (same entry).
const BF16_LARGE_CALL_ROW_GRID_MIN_INPUT_COLUMNS: u32 = 2_048;
/// The fewest tiles of a BF16 call's grid on those tiles: the 0.8B's down projection (3,584 input columns, 8 column tiles) took 42 µs on 64 × 64 tiles against 66 on them at 1,024 rows (64 tiles) but 80 against 67 at 2,048 (128 tiles), and the 35B's output projection 112 against 95 at 1,024 rows (128 tiles) (same entry).
const BF16_LARGE_CALL_ROW_GRID_MIN_TILES: u32 = 128;
const LINEAR_LARGE_CALL_ROW_GRID_TILES: MmaLargeCallRowGridTiles = MmaLargeCallRowGridTiles {
    kernel: DenseProjectionKernel::LinearMmaLargeRowGridTilesStagedByTma,
    tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
    min_call_rows: BF16_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS,
    min_input_columns: BF16_LARGE_CALL_ROW_GRID_MIN_INPUT_COLUMNS,
    min_tiles: BF16_LARGE_CALL_ROW_GRID_MIN_TILES,
};
const SPLIT_OUTPUT_LINEAR_LARGE_CALL_ROW_GRID_TILES: MmaLargeCallRowGridTiles =
    MmaLargeCallRowGridTiles {
        kernel: DenseProjectionKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
        ..LINEAR_LARGE_CALL_ROW_GRID_TILES
    };
const VOCABULARY_LOGIT_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS: u32 = 128;
const VOCABULARY_LOGIT_LARGE_CALL_ROW_GRID_TILES: MmaLargeCallRowGridTiles =
    MmaLargeCallRowGridTiles {
        kernel: DenseProjectionKernel::LogitMmaLargeRowGridTilesStagedByTma,
        min_call_rows: VOCABULARY_LOGIT_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS,
        ..LINEAR_LARGE_CALL_ROW_GRID_TILES
    };
/// Bytes of one BF16 element, the 16-bit `__nv_bfloat16` of CUDA 13.2's `cuda_bf16.h`.
pub(crate) const BF16_ELEMENT_BYTES: NonZeroU32 = NonZeroU32::MIN.saturating_add(1);
/// The alignment of a tensor map's row stride, which must be a multiple of 16 bytes (`globalStrides` of `cuTensorMapEncodeTiled` in CUDA 13.2's `cuda.h`).
pub(crate) const TENSOR_MAP_ROW_STRIDE_ALIGNMENT_BYTES: NonZeroU32 =
    NonZeroU32::MIN.saturating_add(15);
/// The build script's `SPLIT_OUTPUT_SEGMENT_COUNT` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const SPLIT_OUTPUT_SEGMENT_COUNT: usize =
    include!(concat!(env!("OUT_DIR"), "/split_output_segment_count.rs"));
/// The most rows a linear or FP8 projection call runs on tall tiles: row-grid tiles from 33 rows lost 17% at 64 concurrent requests on the 0.8B.
pub(crate) const MMA_TALL_TILES_MAX_CALL_ROWS: c_uint = 64;
/// The fewest column tiles on 64 × 64 row-grid tiles before narrow projections stay on tall tiles up to 64 rows.
pub(crate) const MMA_ROW_GRID_MIN_COLUMN_TILES_ABOVE_TALL: u32 = 128;
pub const LINEAR_SCALE_SILU_SPLIT_K_FACTOR: u32 = 8;
pub const LINEAR_SCALE_SILU_SPLIT_K_MAX_ROWS: u32 = 256;
pub(crate) const LINEAR_SCALE_SILU_SPLIT_K_TALL_MAX_ROWS: u32 = 32;
pub(crate) const LINEAR_SCALE_SILU_SPLIT_K_MAX_OUTPUT_COLUMNS: u32 = 512;
pub(crate) const LINEAR_SCALE_SILU_SPLIT_K_MIN_INPUT_COLUMNS: u32 = 2_048;
pub(crate) const LINEAR_SCALE_SILU_REDUCE_THREADS: u32 = 256;
pub(crate) const LINEAR_STREAM_MIX_TILE_ROWS: u32 = 64;
pub(crate) const LINEAR_STREAM_MIX_TILE_COLUMNS: u32 = 16;
pub(crate) const LINEAR_STREAM_MIX_THREADS: u32 = 128;
pub(crate) const PAIRED_FP8_E4M3_AND_BF16_KERNEL_SELECTOR: DenseProjectionKernelSelector =
    DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
        row_grid_tiles_kernel:
            DenseProjectionKernel::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRows,
    };
pub(crate) const PAIRED_BF16_PROJECTION_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: PAIRED_FP8_E4M3_AND_BF16_KERNEL_SELECTOR,
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument:
        DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16InputRows,
    weight_argument: DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16Weight,
    output_rows_argument:
        DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16OutputRows,
};
pub(crate) const PAIRED_FP8_E4M3_SPLIT_OUTPUT_BUFFER_NAMES: Fp8E4m3SplitOutputBufferNames =
    Fp8E4m3SplitOutputBufferNames {
        input_code_rows:
            DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsInputCodeRows,
        token_scales: DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsTokenScales,
        weight_code_rows:
            DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsWeightCodeRows,
        output_channel_scales:
            DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsOutputChannelScales,
        output_segment_rows:
            DenseProjectionBufferArgument::PairedFp8E4m3AndBf16ProjectionsOutputSegmentRows,
    };
pub(crate) const FP8_E4M3_LINEAR_ROWS_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::Fp8E4m3LinearMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::Fp8E4m3LinearMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRows,
    },
    input_element_bytes: size_of::<u8>(),
    weight_element_bytes: size_of::<u8>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: DenseProjectionBufferArgument::Fp8E4m3LinearRowsInputCodeRows,
    weight_argument: DenseProjectionBufferArgument::Fp8E4m3LinearRowsWeightCodeRows,
    output_rows_argument: DenseProjectionBufferArgument::Fp8E4m3LinearRowsOutputRows,
};
pub(crate) const FP8_E4M3_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR: DenseProjectionKernelSelector =
    DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::Fp8E4m3SplitOutputLinearMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::Fp8E4m3SplitOutputLinearMmaTallTiles,
        row_grid_tiles_kernel:
            DenseProjectionKernel::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRows,
    };
pub(crate) const FP8_E4M3_SPLIT_OUTPUT_LINEAR_ROWS_BUFFER_NAMES: Fp8E4m3SplitOutputBufferNames =
    Fp8E4m3SplitOutputBufferNames {
        input_code_rows: DenseProjectionBufferArgument::Fp8E4m3SplitOutputLinearRowsInputCodeRows,
        token_scales: DenseProjectionBufferArgument::Fp8E4m3SplitOutputLinearRowsTokenScales,
        weight_code_rows: DenseProjectionBufferArgument::Fp8E4m3SplitOutputLinearRowsWeightCodeRows,
        output_channel_scales:
            DenseProjectionBufferArgument::Fp8E4m3SplitOutputLinearRowsOutputChannelScales,
        output_segment_rows:
            DenseProjectionBufferArgument::Fp8E4m3SplitOutputLinearRowsOutputSegmentRows,
    };
pub(crate) const LINEAR_ROWS_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::LinearMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::LinearMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::LinearMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: Some(&LINEAR_LARGE_CALL_ROW_GRID_TILES),
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRowsWhenNarrow,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: DenseProjectionBufferArgument::LinearRowsInputRows,
    weight_argument: DenseProjectionBufferArgument::LinearRowsWeight,
    output_rows_argument: DenseProjectionBufferArgument::LinearRowsOutputRows,
};
pub(crate) const LINEAR_SCALE_SILU_ROWS_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::LinearScaleSiluMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::LinearScaleSiluMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::LinearScaleSiluMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRowsWhenNarrow,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: DenseProjectionBufferArgument::LinearScaleSiluRowsInputRows,
    weight_argument: DenseProjectionBufferArgument::LinearScaleSiluRowsWeight,
    output_rows_argument: DenseProjectionBufferArgument::LinearScaleSiluRowsOutputRows,
};
pub(crate) const ROUTER_AND_SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR: DenseProjectionKernelSelector =
    DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::RouterAndSplitOutputLinearMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::RouterAndSplitOutputLinearMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::RouterAndSplitOutputLinearMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRowsWhenNarrow,
    };
pub(crate) const SPLIT_OUTPUT_LINEAR_KERNEL_SELECTOR: DenseProjectionKernelSelector =
    DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::SplitOutputLinearMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::SplitOutputLinearMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::SplitOutputLinearMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: Some(&SPLIT_OUTPUT_LINEAR_LARGE_CALL_ROW_GRID_TILES),
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRowsWhenNarrow,
    };
pub(crate) const ROUTER_LOGIT_ROWS_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::LogitMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::LogitMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::LogitMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::MaxCallRowsWhenNarrow,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: DenseProjectionBufferArgument::RouterLogitRowsInputRows,
    weight_argument: DenseProjectionBufferArgument::RouterLogitRowsWeight,
    output_rows_argument: DenseProjectionBufferArgument::RouterLogitRowsOutputRows,
};
pub(crate) const VOCABULARY_LOGIT_ROWS_KIND: DenseProjectionKind = DenseProjectionKind {
    kernels: DenseProjectionKernelSelector::MmaTiles {
        short_tiles_kernel: DenseProjectionKernel::LogitMmaShortTiles,
        tall_tiles_kernel: DenseProjectionKernel::LogitMmaTallTiles,
        row_grid_tiles_kernel: DenseProjectionKernel::LogitMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: Some(&VOCABULARY_LOGIT_LARGE_CALL_ROW_GRID_TILES),
        tall_tiles_call_rows: MmaTallTilesCallRows::TallTileRows,
    },
    ..ROUTER_LOGIT_ROWS_KIND
};
/// The clang compile commands of the kernels, which the build script writes (`build/kernel_cubins.rs`).
pub const DENSE_PROJECTION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
