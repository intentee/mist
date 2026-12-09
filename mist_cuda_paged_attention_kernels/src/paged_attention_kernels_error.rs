use std::num::NonZeroU32;

use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernel::PagedAttentionKernel;

#[derive(Debug, Error)]
pub enum PagedAttentionKernelsError {
    #[error(
        "write_kv_cells needs one thread per head dimension, but {head_dimension} dimensions pass the block limit of {max_threads_per_block} threads"
    )]
    WriteKvCellsHeadDimensionPastBlockLimit {
        head_dimension: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "write_kv_cells runs one block row per key-value head, but {key_value_head_count} key-value heads exceed the grid's {max_grid_block_count_y} rows"
    )]
    WriteKvCellsKeyValueHeadCountPastGridLimit {
        key_value_head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "attend_heads stages heads of at most {max_head_dimension} dimensions, fewer than the head dimension {head_dimension}"
    )]
    AttendHeadsHeadDimensionPastStagedMaximum {
        head_dimension: u32,
        max_head_dimension: u32,
    },
    #[error(
        "attend_heads gives each of its {warps} warps whole {mma_columns}-column tiles of a head's values, but the head dimension {head_dimension} is not a multiple of {head_dimension_granularity}"
    )]
    AttendHeadsHeadDimensionNotMultipleOfWarpColumnTiles {
        head_dimension: u32,
        warps: u32,
        mma_columns: u32,
        head_dimension_granularity: u32,
    },
    #[error(
        "attend_heads needs one grid row per key-value head and row block of a query tile, but {key_value_head_count} key-value heads of {row_blocks_per_query_tile_and_key_value_head} row blocks pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    AttendHeadsRowBlocksPastGridLimit {
        key_value_head_count: u32,
        row_blocks_per_query_tile_and_key_value_head: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "attend_heads splits the keys of a token into at most {record_capacity} partial records, fewer than the {key_split_thread_blocks_per_token} key splits of the launch"
    )]
    AttendHeadsKeySplitThreadBlocksPerTokenPastRecordCapacity {
        key_split_thread_blocks_per_token: NonZeroU32,
        record_capacity: NonZeroU32,
    },
    #[error(
        "attend_heads shares each key-value head with a whole group of query heads, but {query_head_count} query heads do not divide among {key_value_head_count} key-value heads"
    )]
    AttendHeadsQueryHeadsNotGroupedByKeyValueHeads {
        query_head_count: u32,
        key_value_head_count: u32,
    },
    #[error(
        "derive_rotary_cosines_and_sines needs one thread per rotated pair, but {rotated_pair_count} pairs pass the block limit of {max_threads_per_block} threads"
    )]
    DeriveRotaryCosinesAndSinesRotatedPairsPastBlockLimit {
        rotated_pair_count: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "normalize_and_rotate_attention_heads gives each head column one thread, but {head_column_count} columns pass the block limit of {max_threads_per_block} threads"
    )]
    NormalizeAndRotateAttentionHeadsHeadColumnsPastBlockLimit {
        head_column_count: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "normalize_and_rotate_attention_heads rotates {rotated_pair_count} column pairs, past the {head_column_count} columns of a head"
    )]
    NormalizeAndRotateAttentionHeadsRotatedColumnsPastHead {
        rotated_pair_count: u32,
        head_column_count: u32,
    },
    #[error(
        "normalize_and_rotate_attention_heads needs one block row per head, but {query_head_count} query heads plus {key_value_head_count} key-value heads pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    NormalizeAndRotateAttentionHeadsHeadsPastGridLimit {
        query_head_count: u32,
        key_value_head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error("a buffer argument of a paged attention launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<PagedAttentionBufferArgument>),
    #[error("a paged attention kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<PagedAttentionKernel>),
    #[error("the paged attention kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<PagedAttentionKernel>),
    #[error("the paged attention kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<PagedAttentionKernel>),
}
