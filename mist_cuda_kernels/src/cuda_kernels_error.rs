use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Debug, Error)]
pub enum CudaKernelsError {
    #[error(
        "attend_heads needs one thread per head dimension, but {head_dimension} dimensions pass the block limit of {max_threads_per_block} threads"
    )]
    AttendHeadsHeadDimensionPastBlockLimit {
        head_dimension: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "attend_heads sums each score across whole warps, but the head dimension {head_dimension} is not a multiple of {threads_per_warp}"
    )]
    AttendHeadsHeadDimensionNotWholeWarps {
        head_dimension: u32,
        threads_per_warp: u32,
    },
    #[error(
        "attend_heads needs one block row per query head, but {query_head_count} heads pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    AttendHeadsQueryHeadCountPastGridLimit {
        query_head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "attend_heads shares each key-value head with a whole group of query heads, but {query_head_count} query heads do not divide among {key_value_head_count} key-value heads"
    )]
    AttendHeadsQueryHeadsNotGroupedByKeyValueHeads {
        query_head_count: u32,
        key_value_head_count: u32,
    },
    #[error("the primary context of the device cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
    #[error(
        "gated_delta_rule_heads needs one thread per value dimension, but {value_dimension} dimensions pass the block limit of {max_threads_per_block} threads"
    )]
    GatedDeltaRuleHeadsValueDimensionPastBlockLimit {
        value_dimension: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "gated_delta_rule_heads needs one block row per value head, but {value_head_count} heads pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    GatedDeltaRuleHeadsValueHeadCountPastGridLimit {
        value_head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "gated_delta_rule_heads shares each query-key head with a whole group of value heads, but {value_head_count} value heads do not divide among {query_key_head_count} query-key heads"
    )]
    GatedDeltaRuleHeadsValueHeadsNotGroupedByQueryKeyHeads {
        value_head_count: u32,
        query_key_head_count: u32,
    },
    #[error("the {kernel:?} kernel is not among the loaded kernels")]
    KernelNotLoaded { kernel: CudaKernel },
    #[error("the {buffer:?} buffer needs a byte count that overflows usize")]
    KernelBufferRequiredByteCountOverflow { buffer: KernelBufferArgument },
    #[error(
        "the {buffer:?} buffer needs {required_byte_count} bytes, but its allocation holds {allocation_byte_count}"
    )]
    KernelBufferTooSmall {
        buffer: KernelBufferArgument,
        required_byte_count: usize,
        allocation_byte_count: usize,
    },
    #[error(
        "rotate_heads needs one block row per head, but {head_count} heads pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    RotateHeadsHeadCountPastGridLimit {
        head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "rotate_heads rotates {rotated_pair_count} column pairs, past the {head_column_count} columns of a head"
    )]
    RotateHeadsRotatedColumnsPastHead {
        rotated_pair_count: u32,
        head_column_count: u32,
    },
    #[error(
        "rotate_heads needs one thread per rotated pair, but {rotated_pair_count} pairs pass the block limit of {max_threads_per_block} threads"
    )]
    RotateHeadsRotatedPairsPastBlockLimit {
        rotated_pair_count: u32,
        max_threads_per_block: u32,
    },
    #[error(
        "causal_convolve_channels needs {channel_block_count} blocks of channels, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    CausalConvolveChannelsChannelBlocksPastGridLimit {
        channel_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "{kernel:?} needs {output_column_block_count} blocks of output columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    ProjectionOutputColumnBlocksPastGridLimit {
        kernel: CudaKernel,
        output_column_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error("the {kernel:?} function is not in its module: CUDA status {}", .status.code)]
    KernelFunctionNotFound {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error("the {kernel:?} module cannot be loaded: CUDA status {}", .status.code)]
    KernelModuleNotLoaded {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error("the {kernel:?} module cannot be unloaded: CUDA status {}", .status.code)]
    KernelModuleNotUnloaded {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error("{kernel:?} did not complete: CUDA status {}", .status.code)]
    KernelNotCompleted {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error("{kernel:?} cannot be launched: CUDA status {}", .status.code)]
    KernelNotLaunched {
        kernel: CudaKernel,
        status: CudaStatus,
    },
}
