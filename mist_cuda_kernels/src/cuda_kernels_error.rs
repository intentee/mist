use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Debug, Error)]
pub enum CudaKernelsError {
    #[error("the add_elements function is not in its module: CUDA status {}", .0.code)]
    AddElementsFunctionNotFound(CudaStatus),
    #[error("the add_elements module cannot be loaded: CUDA status {}", .0.code)]
    AddElementsModuleNotLoaded(CudaStatus),
    #[error("the add_elements module cannot be unloaded: CUDA status {}", .0.code)]
    AddElementsModuleNotUnloaded(CudaStatus),
    #[error("add_elements did not complete: CUDA status {}", .0.code)]
    AddElementsNotCompleted(CudaStatus),
    #[error("add_elements cannot be launched: CUDA status {}", .0.code)]
    AddElementsNotLaunched(CudaStatus),
    #[error("the attend_heads function is not in its module: CUDA status {}", .0.code)]
    AttendHeadsFunctionNotFound(CudaStatus),
    #[error("the attend_heads module cannot be loaded: CUDA status {}", .0.code)]
    AttendHeadsModuleNotLoaded(CudaStatus),
    #[error("the attend_heads module cannot be unloaded: CUDA status {}", .0.code)]
    AttendHeadsModuleNotUnloaded(CudaStatus),
    #[error("attend_heads did not complete: CUDA status {}", .0.code)]
    AttendHeadsNotCompleted(CudaStatus),
    #[error("attend_heads cannot be launched: CUDA status {}", .0.code)]
    AttendHeadsNotLaunched(CudaStatus),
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
    #[error("the gated_delta_rule_heads function is not in its module: CUDA status {}", .0.code)]
    GatedDeltaRuleHeadsFunctionNotFound(CudaStatus),
    #[error("the gated_delta_rule_heads module cannot be loaded: CUDA status {}", .0.code)]
    GatedDeltaRuleHeadsModuleNotLoaded(CudaStatus),
    #[error("the gated_delta_rule_heads module cannot be unloaded: CUDA status {}", .0.code)]
    GatedDeltaRuleHeadsModuleNotUnloaded(CudaStatus),
    #[error("gated_delta_rule_heads did not complete: CUDA status {}", .0.code)]
    GatedDeltaRuleHeadsNotCompleted(CudaStatus),
    #[error("gated_delta_rule_heads cannot be launched: CUDA status {}", .0.code)]
    GatedDeltaRuleHeadsNotLaunched(CudaStatus),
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
    #[error("the gather_embedding_rows function is not in its module: CUDA status {}", .0.code)]
    GatherEmbeddingRowsFunctionNotFound(CudaStatus),
    #[error("the gather_embedding_rows module cannot be loaded: CUDA status {}", .0.code)]
    GatherEmbeddingRowsModuleNotLoaded(CudaStatus),
    #[error("the gather_embedding_rows module cannot be unloaded: CUDA status {}", .0.code)]
    GatherEmbeddingRowsModuleNotUnloaded(CudaStatus),
    #[error("gather_embedding_rows did not complete: CUDA status {}", .0.code)]
    GatherEmbeddingRowsNotCompleted(CudaStatus),
    #[error("gather_embedding_rows cannot be launched: CUDA status {}", .0.code)]
    GatherEmbeddingRowsNotLaunched(CudaStatus),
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
    #[error("the linear_rows function is not in its module: CUDA status {}", .0.code)]
    LinearRowsFunctionNotFound(CudaStatus),
    #[error("the linear_rows module cannot be loaded: CUDA status {}", .0.code)]
    LinearRowsModuleNotLoaded(CudaStatus),
    #[error("the linear_rows module cannot be unloaded: CUDA status {}", .0.code)]
    LinearRowsModuleNotUnloaded(CudaStatus),
    #[error("linear_rows did not complete: CUDA status {}", .0.code)]
    LinearRowsNotCompleted(CudaStatus),
    #[error("linear_rows cannot be launched: CUDA status {}", .0.code)]
    LinearRowsNotLaunched(CudaStatus),
    #[error("the rms_norm_rows function is not in its module: CUDA status {}", .0.code)]
    RmsNormRowsFunctionNotFound(CudaStatus),
    #[error("the rms_norm_rows module cannot be loaded: CUDA status {}", .0.code)]
    RmsNormRowsModuleNotLoaded(CudaStatus),
    #[error("the rms_norm_rows module cannot be unloaded: CUDA status {}", .0.code)]
    RmsNormRowsModuleNotUnloaded(CudaStatus),
    #[error("rms_norm_rows did not complete: CUDA status {}", .0.code)]
    RmsNormRowsNotCompleted(CudaStatus),
    #[error("rms_norm_rows cannot be launched: CUDA status {}", .0.code)]
    RmsNormRowsNotLaunched(CudaStatus),
    #[error(
        "rotate_heads needs one block row per head, but {head_count} heads pass the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    RotateHeadsHeadCountPastGridLimit {
        head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error("the rotate_heads function is not in its module: CUDA status {}", .0.code)]
    RotateHeadsFunctionNotFound(CudaStatus),
    #[error("the rotate_heads module cannot be loaded: CUDA status {}", .0.code)]
    RotateHeadsModuleNotLoaded(CudaStatus),
    #[error("the rotate_heads module cannot be unloaded: CUDA status {}", .0.code)]
    RotateHeadsModuleNotUnloaded(CudaStatus),
    #[error("rotate_heads did not complete: CUDA status {}", .0.code)]
    RotateHeadsNotCompleted(CudaStatus),
    #[error("rotate_heads cannot be launched: CUDA status {}", .0.code)]
    RotateHeadsNotLaunched(CudaStatus),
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
    #[error("the swiglu_elements function is not in its module: CUDA status {}", .0.code)]
    SwigluElementsFunctionNotFound(CudaStatus),
    #[error("the swiglu_elements module cannot be loaded: CUDA status {}", .0.code)]
    SwigluElementsModuleNotLoaded(CudaStatus),
    #[error("the swiglu_elements module cannot be unloaded: CUDA status {}", .0.code)]
    SwigluElementsModuleNotUnloaded(CudaStatus),
    #[error("swiglu_elements did not complete: CUDA status {}", .0.code)]
    SwigluElementsNotCompleted(CudaStatus),
    #[error("swiglu_elements cannot be launched: CUDA status {}", .0.code)]
    SwigluElementsNotLaunched(CudaStatus),
    #[error("the write_key_value_slots function is not in its module: CUDA status {}", .0.code)]
    WriteKeyValueSlotsFunctionNotFound(CudaStatus),
    #[error("the write_key_value_slots module cannot be loaded: CUDA status {}", .0.code)]
    WriteKeyValueSlotsModuleNotLoaded(CudaStatus),
    #[error("the write_key_value_slots module cannot be unloaded: CUDA status {}", .0.code)]
    WriteKeyValueSlotsModuleNotUnloaded(CudaStatus),
    #[error("write_key_value_slots did not complete: CUDA status {}", .0.code)]
    WriteKeyValueSlotsNotCompleted(CudaStatus),
    #[error("write_key_value_slots cannot be launched: CUDA status {}", .0.code)]
    WriteKeyValueSlotsNotLaunched(CudaStatus),
    #[error(
        "causal_convolve_channels needs {channel_block_count} blocks of channels, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    CausalConvolveChannelsChannelBlocksPastGridLimit {
        channel_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error("the causal_convolve_channels function is not in its module: CUDA status {}", .0.code)]
    CausalConvolveChannelsFunctionNotFound(CudaStatus),
    #[error("the causal_convolve_channels module cannot be loaded: CUDA status {}", .0.code)]
    CausalConvolveChannelsModuleNotLoaded(CudaStatus),
    #[error("the causal_convolve_channels module cannot be unloaded: CUDA status {}", .0.code)]
    CausalConvolveChannelsModuleNotUnloaded(CudaStatus),
    #[error("causal_convolve_channels did not complete: CUDA status {}", .0.code)]
    CausalConvolveChannelsNotCompleted(CudaStatus),
    #[error("causal_convolve_channels cannot be launched: CUDA status {}", .0.code)]
    CausalConvolveChannelsNotLaunched(CudaStatus),
    #[error("the gated_rms_norm_rows function is not in its module: CUDA status {}", .0.code)]
    GatedRmsNormRowsFunctionNotFound(CudaStatus),
    #[error("the gated_rms_norm_rows module cannot be loaded: CUDA status {}", .0.code)]
    GatedRmsNormRowsModuleNotLoaded(CudaStatus),
    #[error("the gated_rms_norm_rows module cannot be unloaded: CUDA status {}", .0.code)]
    GatedRmsNormRowsModuleNotUnloaded(CudaStatus),
    #[error("gated_rms_norm_rows did not complete: CUDA status {}", .0.code)]
    GatedRmsNormRowsNotCompleted(CudaStatus),
    #[error("gated_rms_norm_rows cannot be launched: CUDA status {}", .0.code)]
    GatedRmsNormRowsNotLaunched(CudaStatus),
    #[error("the l2_normalize_rows function is not in its module: CUDA status {}", .0.code)]
    L2NormalizeRowsFunctionNotFound(CudaStatus),
    #[error("the l2_normalize_rows module cannot be loaded: CUDA status {}", .0.code)]
    L2NormalizeRowsModuleNotLoaded(CudaStatus),
    #[error("the l2_normalize_rows module cannot be unloaded: CUDA status {}", .0.code)]
    L2NormalizeRowsModuleNotUnloaded(CudaStatus),
    #[error("l2_normalize_rows did not complete: CUDA status {}", .0.code)]
    L2NormalizeRowsNotCompleted(CudaStatus),
    #[error("l2_normalize_rows cannot be launched: CUDA status {}", .0.code)]
    L2NormalizeRowsNotLaunched(CudaStatus),
    #[error("the sigmoid_gate_elements function is not in its module: CUDA status {}", .0.code)]
    SigmoidGateElementsFunctionNotFound(CudaStatus),
    #[error("the sigmoid_gate_elements module cannot be loaded: CUDA status {}", .0.code)]
    SigmoidGateElementsModuleNotLoaded(CudaStatus),
    #[error("the sigmoid_gate_elements module cannot be unloaded: CUDA status {}", .0.code)]
    SigmoidGateElementsModuleNotUnloaded(CudaStatus),
    #[error("sigmoid_gate_elements did not complete: CUDA status {}", .0.code)]
    SigmoidGateElementsNotCompleted(CudaStatus),
    #[error("sigmoid_gate_elements cannot be launched: CUDA status {}", .0.code)]
    SigmoidGateElementsNotLaunched(CudaStatus),
    #[error("the logit_rows function is not in its module: CUDA status {}", .0.code)]
    LogitRowsFunctionNotFound(CudaStatus),
    #[error("the logit_rows module cannot be loaded: CUDA status {}", .0.code)]
    LogitRowsModuleNotLoaded(CudaStatus),
    #[error("the logit_rows module cannot be unloaded: CUDA status {}", .0.code)]
    LogitRowsModuleNotUnloaded(CudaStatus),
    #[error("logit_rows did not complete: CUDA status {}", .0.code)]
    LogitRowsNotCompleted(CudaStatus),
    #[error("logit_rows cannot be launched: CUDA status {}", .0.code)]
    LogitRowsNotLaunched(CudaStatus),
    #[error(
        "{kernel:?} needs {output_column_block_count} blocks of output columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    ProjectionOutputColumnBlocksPastGridLimit {
        kernel: CudaKernel,
        output_column_block_count: u32,
        max_grid_block_count_y: u32,
    },
}
