use std::ffi::CStr;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::attention_tiling::AttentionTiling;
use crate::cuda_kernel::CudaKernel;
use crate::fp8_e4m3_split_output_buffer_names::Fp8E4m3SplitOutputBufferNames;
use crate::gather_kernel::GatherKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::layer_norm_kernel::LayerNormKernel;
use crate::mixture_of_experts_limits::MixtureOfExpertsLimits;
use crate::mma_large_call_row_grid_tiles::MmaLargeCallRowGridTiles;
use crate::mma_row_grid_tile::MmaRowGridTile;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;
use crate::offline_quantization_kernel_shapes::OfflineQuantizationKernelShapes;
use crate::projection_kernel::ProjectionKernel;
use crate::projection_kernels::ProjectionKernels;
use crate::projection_tile::ProjectionTile;

/// The fewest rows of a BF16 linear or split-output call on the 128 × 128 tiles staged by tensor maps: the 35B's q|k|v|z and output projections took 271 / 112 µs per call on 64 × 64 tiles against 265 / 95 on them at 1,024 rows, but 140 / 58 against 158 / 94 at 512 (TODO.md, "BF16 row grids staged by tensor maps").
const BF16_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS: u32 = 1_024;
/// The fewest input columns of a BF16 call on those tiles: at 2,048 rows the 0.8B's split output and gate/up (1,024 input columns) took 182 / 156 µs on 64 × 64 tiles against 203 / 159 on them, the 35B's q|k|v|z and output projections (2,048 and 4,096) 555 / 199 against 521 / 190 (same entry).
const BF16_LARGE_CALL_ROW_GRID_MIN_INPUT_COLUMNS: u32 = 2_048;
/// The fewest tiles of a BF16 call's grid on those tiles: the 0.8B's down projection (3,584 input columns, 8 column tiles) took 42 µs on 64 × 64 tiles against 66 on them at 1,024 rows (64 tiles) but 80 against 67 at 2,048 (128 tiles), and the 35B's output projection 112 against 95 at 1,024 rows (128 tiles) (same entry).
const BF16_LARGE_CALL_ROW_GRID_MIN_TILES: u32 = 128;
const LINEAR_LARGE_CALL_ROW_GRID_TILES: MmaLargeCallRowGridTiles = MmaLargeCallRowGridTiles {
    kernel: CudaKernel::LinearMmaLargeRowGridTilesStagedByTma,
    tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
    min_call_rows: BF16_LARGE_CALL_ROW_GRID_MIN_CALL_ROWS,
    min_input_columns: BF16_LARGE_CALL_ROW_GRID_MIN_INPUT_COLUMNS,
    min_tiles: BF16_LARGE_CALL_ROW_GRID_MIN_TILES,
};
const SPLIT_OUTPUT_LINEAR_LARGE_CALL_ROW_GRID_TILES: MmaLargeCallRowGridTiles =
    MmaLargeCallRowGridTiles {
        kernel: CudaKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
        ..LINEAR_LARGE_CALL_ROW_GRID_TILES
    };
/// The most thread blocks along grid y: `max_grid_dim_y` = 64 × 1024 − 1 of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `__common_arch_traits`).
pub(crate) const MAX_GRID_BLOCK_COUNT_Y: c_uint = 65_535;
/// The build script's `GRAM_*`, `CHOLESKY_*` and `GPTQ_*` shape constants and `mist_gptq`'s `CHOLESKY_BLOCK_COLUMNS` (`build/kernel_cubins.rs`), whose docs state their sources.
pub(crate) const OFFLINE_QUANTIZATION_KERNEL_SHAPES: OfflineQuantizationKernelShapes = include!(
    concat!(env!("OUT_DIR"), "/offline_quantization_kernel_shapes.rs")
);
/// The build script's `MAX_THREADS_PER_BLOCK` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const MAX_THREADS_PER_BLOCK: c_uint =
    include!(concat!(env!("OUT_DIR"), "/max_threads_per_block.rs"));
/// The build script's `ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/add_rms_norm_max_columns_per_thread.rs"
));
/// The build script's `FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD: c_uint =
    include!(concat!(
        env!("OUT_DIR"),
        "/fp8_e4m3_token_quantization_max_input_vectors_per_thread.rs"
    ));
/// Threads of one convolution channel block: 2,048-token prefills measured fastest at 128 against 256, 512 and 1,024 (TODO.md, "Convolution channel blocks of 128 threads").
pub(crate) const CONVOLUTION_CHANNEL_BLOCK_THREADS: c_uint = 128;
/// Rows of one gated RMS norm thread block, a warp each: 4 / 8 / 16 / 32 rows measured 49.4 / 49.7 / 50.8 / 71.7 µs per call on the 27B and 14.0 / 13.8 / 14.0 / 18.9 µs on the 0.8B at 2,048 tokens (TODO.md, "Gated RMS norm a warp per row").
pub(crate) const GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK: NonZeroU32 =
    NonZeroU32::MIN.saturating_add(7);
/// Threads per warp: `warp_size` = 32 in CUDA 13.2's CCCL `cuda/__device/arch_traits.h`.
pub const THREADS_PER_WARP: c_uint = 32;
/// Warp schedulers per multiprocessor: each SM has four sub partitions with a warp scheduler each (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Streaming Multiprocessor").
pub(crate) const WARP_SCHEDULERS_PER_MULTIPROCESSOR: c_uint = 4;
/// The build script's `ATTENTION_*` constants (`build/kernel_cubins.rs`), whose docs state their sources.
pub(crate) const ATTENTION_TILING: AttentionTiling =
    include!(concat!(env!("OUT_DIR"), "/attention_tiling.rs"));
/// Bytes of one BF16 element, the 16-bit `__nv_bfloat16` of CUDA 13.2's `cuda_bf16.h`.
pub(crate) const BF16_ELEMENT_BYTES: NonZeroU32 = NonZeroU32::MIN.saturating_add(1);
/// `CU_TENSOR_MAP_DATA_TYPE_UINT8` = 0 in CUDA 13.2's `cuda.h`: tensor maps address operand rows as bytes.
pub(crate) const TENSOR_MAP_UINT8_DATA_TYPE: c_uint = 0;
/// `CU_TENSOR_MAP_INTERLEAVE_NONE` = 0 in CUDA 13.2's `cuda.h`.
pub(crate) const TENSOR_MAP_INTERLEAVE_NONE: c_uint = 0;
/// `CU_TENSOR_MAP_L2_PROMOTION_L2_128B` = 2 in CUDA 13.2's `cuda.h`, the promotion the vendored CUTLASS v4.8.1 gives its tensor maps (`tma_l2Promotion` in `cute/atom/copy_traits_sm90_tma.hpp`).
pub(crate) const TENSOR_MAP_L2_128_BYTE_PROMOTION: c_uint = 2;
/// `CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE` = 0 in CUDA 13.2's `cuda.h`: elements past the tensor are copied as zeros, not as the NaN of `CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA`.
pub(crate) const TENSOR_MAP_OUT_OF_BOUNDS_ZERO_FILL: c_uint = 0;
/// One element per step along both dimensions, so a tile copies its whole box (`elementStrides` of `cuTensorMapEncodeTiled` in CUDA 13.2's `cuda.h`).
pub(crate) const TENSOR_MAP_ELEMENT_STRIDES: [u32; 2] = [1, 1];
/// The alignment of a tensor map's row stride, which must be a multiple of 16 bytes (`globalStrides` of `cuTensorMapEncodeTiled` in CUDA 13.2's `cuda.h`).
pub(crate) const TENSOR_MAP_ROW_STRIDE_ALIGNMENT_BYTES: NonZeroU32 =
    NonZeroU32::MIN.saturating_add(15);
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` = 6 in CUDA 13.2's `cuda.h`.
pub(crate) const PROGRAMMATIC_STREAM_SERIALIZATION_ATTRIBUTE_ID: c_uint = 6;
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` = 8 in CUDA 13.2's `cuda.h`.
pub(crate) const MAX_DYNAMIC_SHARED_SIZE_BYTES_ATTRIBUTE_ID: c_int = 8;
pub(crate) const DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL: &CStr = c"dynamic_shared_memory_bytes";
/// Warps of a one-row projection block, one per output column: two columns cannot launch the 248,320-column LM head within the grid, and four and eight measured the same (commit `1dd52ce`; TODO.md, "the one-row kernel runs 8 columns per block").
pub(crate) const PROJECTION_ROWS_KERNEL_WARPS: c_uint = 8;
/// The most rows × row-tile column blocks a projection runs on the rows kernel: the measured crossover to the row-tile kernel (commit `5d07a3f`; TODO.md, "row tiles run only when rows × column blocks > 512").
pub(crate) const PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS: c_uint = 512;
/// The build script's `SPLIT_OUTPUT_SEGMENT_COUNT` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const SPLIT_OUTPUT_SEGMENT_COUNT: usize =
    include!(concat!(env!("OUT_DIR"), "/split_output_segment_count.rs"));
/// The build script's `PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/projection_rows_kernel_rows_per_group.rs"
));
/// The build script's `DELTA_RULE_TILE_COLUMNS` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_TILE_COLUMNS: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_tile_columns.rs"));
/// The build script's `DELTA_RULE_WARPS_PER_TILE` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_WARPS_PER_TILE: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_warps_per_tile.rs"));
/// The build script's `DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_bf16_per_smallest_staged_copy.rs"
));
/// The build script's `DELTA_RULE_LARGEST_STAGED_COPY_BYTES` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_LARGEST_STAGED_COPY_BYTES: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_largest_staged_copy_bytes.rs"
));
/// The build script's `DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_value_heads_per_query_key_head_capacity.rs"
));
/// The build script's `DELTA_RULE_MAX_KEY_DIMENSION` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_MAX_KEY_DIMENSION: c_uint =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_max_key_dimension.rs"));
/// The build script's `CONVOLUTION_TOKEN_CHUNK_TOKENS` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const CONVOLUTION_TOKEN_CHUNK_TOKENS: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/convolution_token_chunk_tokens.rs"
));
/// The build script's `CONVOLUTION_MAX_KERNEL_SIZE` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const CONVOLUTION_MAX_KERNEL_SIZE: c_uint =
    include!(concat!(env!("OUT_DIR"), "/convolution_max_kernel_size.rs"));
/// The build script's `DELTA_RULE_CHUNK_TOKENS` (`build/kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_CHUNK_TOKENS: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/tokens_per_delta_rule_chunk.rs"));
/// The build script's `MAX_EXPERT_COUNT` and `MAX_EXPERTS_PER_TOKEN` (`build/kernel_cubins.rs`), whose docs state their sources.
pub(crate) const MIXTURE_OF_EXPERTS_LIMITS: MixtureOfExpertsLimits =
    include!(concat!(env!("OUT_DIR"), "/mixture_of_experts_limits.rs"));
/// The build script's `PROJECTION_TILE_*`, `MMA_*` and `NVFP4_EXPERT_TILE_*` constants (`build/kernel_cubins.rs`), whose docs state their sources.
pub(crate) const PROJECTION_TILE: ProjectionTile =
    include!(concat!(env!("OUT_DIR"), "/projection_tile.rs"));
pub(crate) const GATHER_EMBEDDING_ROWS_KERNEL: GatherKernel = GatherKernel {
    embedding_element_bytes: size_of::<u16>(),
    embedding_rows_argument: KernelBufferArgument::GatherEmbeddingRowsEmbeddingRows,
    token_ids_argument: KernelBufferArgument::GatherEmbeddingRowsTokenIds,
    gathered_rows_argument: KernelBufferArgument::GatherEmbeddingRowsGatheredRows,
};
pub(crate) const GATHER_F32_EMBEDDING_ROWS_KERNEL: GatherKernel = GatherKernel {
    embedding_element_bytes: size_of::<f32>(),
    embedding_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsEmbeddingRows,
    token_ids_argument: KernelBufferArgument::GatherF32EmbeddingRowsTokenIds,
    gathered_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsGatheredRows,
};
pub(crate) const F32_AFFINE_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::RowsAndRowTiles {
        rows_kernel: CudaKernel::F32AffineRows,
        row_tiles_kernel: CudaKernel::F32AffineRowTiles,
    },
    input_element_bytes: size_of::<f32>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32AffineRowsInputRows,
    weight_argument: KernelBufferArgument::F32AffineRowsWeight,
    output_rows_argument: KernelBufferArgument::F32AffineRowsOutputRows,
};
pub(crate) const PAIRED_FP8_E4M3_AND_BF16_PROJECTION_KERNELS: ProjectionKernels =
    ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
        tall_tiles_kernel: CudaKernel::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
        row_grid_tiles_kernel:
            CudaKernel::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToMaxCallRows,
    };
pub(crate) const PAIRED_BF16_PROJECTION_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: PAIRED_FP8_E4M3_AND_BF16_PROJECTION_KERNELS,
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16InputRows,
    weight_argument: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16Weight,
    output_rows_argument: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsBf16OutputRows,
};
pub(crate) const PAIRED_FP8_E4M3_SPLIT_OUTPUT_BUFFER_NAMES: Fp8E4m3SplitOutputBufferNames =
    Fp8E4m3SplitOutputBufferNames {
        input_code_rows: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsInputCodeRows,
        token_scales: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsTokenScales,
        weight_code_rows: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsWeightCodeRows,
        output_channel_scales:
            KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsOutputChannelScales,
        output_segment_rows: KernelBufferArgument::PairedFp8E4m3AndBf16ProjectionsOutputSegmentRows,
    };
pub(crate) const FP8_E4M3_LINEAR_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::Fp8E4m3LinearMmaShortTiles,
        tall_tiles_kernel: CudaKernel::Fp8E4m3LinearMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToMaxCallRows,
    },
    input_element_bytes: size_of::<u8>(),
    weight_element_bytes: size_of::<u8>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::Fp8E4m3LinearRowsInputCodeRows,
    weight_argument: KernelBufferArgument::Fp8E4m3LinearRowsWeightCodeRows,
    output_rows_argument: KernelBufferArgument::Fp8E4m3LinearRowsOutputRows,
};
pub(crate) const FP8_E4M3_SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS: ProjectionKernels =
    ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::Fp8E4m3SplitOutputLinearMmaShortTiles,
        tall_tiles_kernel: CudaKernel::Fp8E4m3SplitOutputLinearMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
        row_grid_tile: PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToMaxCallRows,
    };
pub(crate) const FP8_E4M3_SPLIT_OUTPUT_LINEAR_ROWS_BUFFER_NAMES: Fp8E4m3SplitOutputBufferNames =
    Fp8E4m3SplitOutputBufferNames {
        input_code_rows: KernelBufferArgument::Fp8E4m3SplitOutputLinearRowsInputCodeRows,
        token_scales: KernelBufferArgument::Fp8E4m3SplitOutputLinearRowsTokenScales,
        weight_code_rows: KernelBufferArgument::Fp8E4m3SplitOutputLinearRowsWeightCodeRows,
        output_channel_scales:
            KernelBufferArgument::Fp8E4m3SplitOutputLinearRowsOutputChannelScales,
        output_segment_rows: KernelBufferArgument::Fp8E4m3SplitOutputLinearRowsOutputSegmentRows,
    };
pub(crate) const F32_LAYER_NORM_ROWS_KERNEL: LayerNormKernel = LayerNormKernel {
    input_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32LayerNormRowsInputRows,
    weight_argument: KernelBufferArgument::F32LayerNormRowsWeight,
    bias_argument: KernelBufferArgument::F32LayerNormRowsBias,
    output_rows_argument: KernelBufferArgument::F32LayerNormRowsOutputRows,
};
pub(crate) const F32_WEIGHT_LOGIT_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::RowsAndRowTiles {
        rows_kernel: CudaKernel::F32WeightLogitRows,
        row_tiles_kernel: CudaKernel::F32WeightLogitRowTiles,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<f32>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32WeightLogitRowsInputRows,
    weight_argument: KernelBufferArgument::F32WeightLogitRowsWeight,
    output_rows_argument: KernelBufferArgument::F32WeightLogitRowsOutputRows,
};
pub(crate) const LAYER_NORM_ROWS_KERNEL: LayerNormKernel = LayerNormKernel {
    input_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::LayerNormRowsInputRows,
    weight_argument: KernelBufferArgument::LayerNormRowsWeight,
    bias_argument: KernelBufferArgument::LayerNormRowsBias,
    output_rows_argument: KernelBufferArgument::LayerNormRowsOutputRows,
};
pub(crate) const LINEAR_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::LinearMmaShortTiles,
        tall_tiles_kernel: CudaKernel::LinearMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::LinearMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: Some(&LINEAR_LARGE_CALL_ROW_GRID_TILES),
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToMaxCallRows,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::LinearRowsInputRows,
    weight_argument: KernelBufferArgument::LinearRowsWeight,
    output_rows_argument: KernelBufferArgument::LinearRowsOutputRows,
};
pub(crate) const SPLIT_OUTPUT_LINEAR_PROJECTION_KERNELS: ProjectionKernels =
    ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::SplitOutputLinearMmaShortTiles,
        tall_tiles_kernel: CudaKernel::SplitOutputLinearMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::SplitOutputLinearMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: Some(&SPLIT_OUTPUT_LINEAR_LARGE_CALL_ROW_GRID_TILES),
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToTallTileRows,
    };
pub(crate) const ROUTER_LOGIT_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::LogitMmaShortTiles,
        tall_tiles_kernel: CudaKernel::LogitMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::LogitMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToMaxCallRows,
    },
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::LogitRowsInputRows,
    weight_argument: KernelBufferArgument::LogitRowsWeight,
    output_rows_argument: KernelBufferArgument::LogitRowsOutputRows,
};
pub(crate) const VOCABULARY_LOGIT_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    kernels: ProjectionKernels::MmaTiles {
        short_tiles_kernel: CudaKernel::LogitMmaShortTiles,
        tall_tiles_kernel: CudaKernel::LogitMmaTallTiles,
        row_grid_tiles_kernel: CudaKernel::LogitMmaRowGridTiles,
        row_grid_tile: PROJECTION_TILE.mma_row_grid_tile,
        large_call_row_grid_tiles: None,
        tall_tiles_call_rows: MmaTallTilesCallRows::UpToTallTileRows,
    },
    ..ROUTER_LOGIT_ROWS_KERNEL
};
/// The build script's `MMA_CHAIN_SEGMENT_COUNT` (`build/kernel_cubins.rs`), whose doc states its source.
pub const MMA_CHAIN_SEGMENT_COUNT: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/mma_chain_segment_count.rs"));
/// The build script's `PROJECTION_TILE_VECTOR_LOAD_BYTES` (`build/kernel_cubins.rs`, whose doc states its source) over the two bytes of a BF16.
pub(crate) const BF16_ELEMENTS_PER_VECTOR_LOAD: NonZeroU32 = include!(concat!(
    env!("OUT_DIR"),
    "/bf16_elements_per_vector_load.rs"
));
/// The alignment of the f64 values a kernel loads and stores: CUDA accesses an 8-byte word only at an address that is a multiple of its size (CUDA C++ Programming Guide, "Device Memory Accesses"), and a misaligned one fails the kernel.
pub(crate) const F64_ALIGNMENT_BYTES: u64 = 8;
