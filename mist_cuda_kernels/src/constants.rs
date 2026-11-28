use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::cuda_kernel::CudaKernel;
use crate::gather_kernel::GatherKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::layer_norm_kernel::LayerNormKernel;
use crate::mixture_of_experts_limits::MixtureOfExpertsLimits;
use crate::projection_kernel::ProjectionKernel;
use crate::projection_tile::ProjectionTile;

pub const MAX_GRID_BLOCK_COUNT_Y: c_uint = 65_535;
pub const MAX_THREADS_PER_BLOCK: c_uint =
    include!(concat!(env!("OUT_DIR"), "/max_threads_per_block.rs"));
pub const THREADS_PER_WARP: c_uint = 32;
pub const ATTENTION_KEY_SLICE_COUNT: c_uint = 4;
pub const PROGRAMMATIC_STREAM_SERIALIZATION_ATTRIBUTE_ID: c_uint = 6;
pub const PROJECTION_ROWS_KERNEL_WARPS: c_uint = 8;
pub const EXPERT_ROWS_KERNEL_MAX_ASSIGNMENT_COUNT: c_uint = 16;
pub const PROJECTION_ROWS_KERNEL_MAX_ROWS_TIMES_ROW_TILE_COLUMN_BLOCKS: c_uint = 512;
pub const SPLIT_OUTPUT_SEGMENT_COUNT: usize =
    include!(concat!(env!("OUT_DIR"), "/split_output_segment_count.rs"));
pub const PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/projection_rows_kernel_rows_per_group.rs"
));
pub const DELTA_RULE_BLOCK_COLUMNS: NonZeroU32 = NonZeroU32::MIN.saturating_add(31);
pub const DELTA_RULE_COLUMN_PART_ROWS: c_uint =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_column_part_rows.rs"));
pub const MIXTURE_OF_EXPERTS_LIMITS: MixtureOfExpertsLimits =
    include!(concat!(env!("OUT_DIR"), "/mixture_of_experts_limits.rs"));
pub const PROJECTION_TILE: ProjectionTile =
    include!(concat!(env!("OUT_DIR"), "/projection_tile.rs"));
pub const GATHER_EMBEDDING_ROWS_KERNEL: GatherKernel = GatherKernel {
    embedding_element_bytes: size_of::<u16>(),
    embedding_rows_argument: KernelBufferArgument::GatherEmbeddingRowsEmbeddingRows,
    token_ids_argument: KernelBufferArgument::GatherEmbeddingRowsTokenIds,
    gathered_rows_argument: KernelBufferArgument::GatherEmbeddingRowsGatheredRows,
};
pub const GATHER_F32_EMBEDDING_ROWS_KERNEL: GatherKernel = GatherKernel {
    embedding_element_bytes: size_of::<f32>(),
    embedding_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsEmbeddingRows,
    token_ids_argument: KernelBufferArgument::GatherF32EmbeddingRowsTokenIds,
    gathered_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsGatheredRows,
};
pub const F32_AFFINE_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    rows_kernel: CudaKernel::F32AffineRows,
    row_tiles_kernel: CudaKernel::F32AffineRowTiles,
    input_element_bytes: size_of::<f32>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32AffineRowsInputRows,
    weight_argument: KernelBufferArgument::F32AffineRowsWeight,
    output_rows_argument: KernelBufferArgument::F32AffineRowsOutputRows,
};
pub const F32_LAYER_NORM_ROWS_KERNEL: LayerNormKernel = LayerNormKernel {
    input_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32LayerNormRowsInputRows,
    weight_argument: KernelBufferArgument::F32LayerNormRowsWeight,
    bias_argument: KernelBufferArgument::F32LayerNormRowsBias,
    output_rows_argument: KernelBufferArgument::F32LayerNormRowsOutputRows,
};
pub const F32_WEIGHT_LOGIT_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    rows_kernel: CudaKernel::F32WeightLogitRows,
    row_tiles_kernel: CudaKernel::F32WeightLogitRowTiles,
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<f32>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::F32WeightLogitRowsInputRows,
    weight_argument: KernelBufferArgument::F32WeightLogitRowsWeight,
    output_rows_argument: KernelBufferArgument::F32WeightLogitRowsOutputRows,
};
pub const LAYER_NORM_ROWS_KERNEL: LayerNormKernel = LayerNormKernel {
    input_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::LayerNormRowsInputRows,
    weight_argument: KernelBufferArgument::LayerNormRowsWeight,
    bias_argument: KernelBufferArgument::LayerNormRowsBias,
    output_rows_argument: KernelBufferArgument::LayerNormRowsOutputRows,
};
pub const LINEAR_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    rows_kernel: CudaKernel::LinearRows,
    row_tiles_kernel: CudaKernel::LinearRowTiles,
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<u16>(),
    input_rows_argument: KernelBufferArgument::LinearRowsInputRows,
    weight_argument: KernelBufferArgument::LinearRowsWeight,
    output_rows_argument: KernelBufferArgument::LinearRowsOutputRows,
};
pub const LOGIT_ROWS_KERNEL: ProjectionKernel = ProjectionKernel {
    rows_kernel: CudaKernel::LogitRows,
    row_tiles_kernel: CudaKernel::LogitRowTiles,
    input_element_bytes: size_of::<u16>(),
    weight_element_bytes: size_of::<u16>(),
    output_element_bytes: size_of::<f32>(),
    input_rows_argument: KernelBufferArgument::LogitRowsInputRows,
    weight_argument: KernelBufferArgument::LogitRowsWeight,
    output_rows_argument: KernelBufferArgument::LogitRowsOutputRows,
};
