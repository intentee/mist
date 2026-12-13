use std::num::NonZeroU32;

use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;

#[derive(Debug, Error)]
pub enum GatedDeltaRuleKernelsError {
    #[error("a buffer argument of a gated delta rule launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<GatedDeltaRuleBufferArgument>),
    #[error(
        "gated_delta_rule_heads stages key rows in copies of at least {bf16_per_smallest_staged_copy} BF16 values, which do not divide a row of {key_dimension} keys"
    )]
    GatedDeltaRuleHeadsKeyDimensionNotWholeStagedCopies {
        key_dimension: u32,
        bf16_per_smallest_staged_copy: u32,
    },
    #[error(
        "gated_delta_rule_heads runs one block per {tile_columns}-column tile, {tiles_per_head} for each of {value_head_count} value heads, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    GatedDeltaRuleHeadsTilesPastGridLimit {
        value_head_count: u32,
        tiles_per_head: u32,
        tile_columns: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "{fragment_count} recurrent state fragments from fragment {first_fragment} reach past the {fragments_per_sequence_slot} fragments of a sequence slot"
    )]
    RecurrentStateFragmentsPastSequenceSlot {
        first_fragment: u32,
        fragment_count: u32,
        fragments_per_sequence_slot: NonZeroU32,
    },
    #[error(
        "convolve_channels_and_derive_token_gates derives one gate per token and value head, but {token_count} tokens of {value_head_count} heads exceed u32"
    )]
    DeriveDeltaRuleTokenGatesTokenGateCountExceedsU32 {
        token_count: u32,
        value_head_count: u32,
    },
    #[error(
        "gated_delta_rule_heads stages value rows in copies of at least {bf16_per_smallest_staged_copy} BF16 values, which do not divide a value head of {value_dimension} columns"
    )]
    GatedDeltaRuleHeadsValueDimensionNotWholeStagedCopies {
        value_dimension: u32,
        bf16_per_smallest_staged_copy: u32,
    },
    #[error(
        "gated_delta_rule_heads stages rows in copies of up to {largest_staged_copy_bytes} bytes, so {argument:?} must start on a {largest_staged_copy_bytes}-byte boundary"
    )]
    GatedDeltaRuleHeadsArgumentNotOnStagedCopyBoundary {
        argument: GatedDeltaRuleBufferArgument,
        largest_staged_copy_bytes: u64,
    },
    #[error(
        "gated_delta_rule_heads stages value rows in copies of at least {bf16_per_smallest_staged_copy} BF16 values, so value rows of {row_column_count} columns from column {first_column} must start on those copies' boundaries"
    )]
    GatedDeltaRuleHeadsValueRowsNotOnStagedCopyBoundaries {
        row_column_count: u32,
        first_column: u32,
        bf16_per_smallest_staged_copy: u32,
    },
    #[error(
        "gated_delta_rule_heads holds at most {max_key_dimension} keys of a head, fewer than the key dimension {key_dimension}"
    )]
    GatedDeltaRuleHeadsKeyDimensionAboveMax {
        key_dimension: u32,
        max_key_dimension: u32,
    },
    #[error(
        "gated_delta_rule_heads shares each query-key head with a whole group of value heads, but {value_head_count} value heads do not divide among {query_key_head_count} query-key heads"
    )]
    GatedDeltaRuleHeadsValueHeadsNotGroupedByQueryKeyHeads {
        value_head_count: u32,
        query_key_head_count: u32,
    },
    #[error(
        "convolve_channels_and_derive_token_gates needs {channel_block_count} blocks of channels, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    CausalConvolveChannelsChannelBlocksPastGridLimit {
        channel_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "convolve_channels_and_derive_token_gates holds convolution kernels of at most {max_kernel_size} taps in registers, not {kernel_size}"
    )]
    CausalConvolveChannelsKernelLongerThanItsMaximum {
        kernel_size: u32,
        max_kernel_size: u32,
    },
    #[error(
        "commit_convolution_history needs {block_count_y} sequence-layer blocks along y, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    CommitConvolutionHistoryBlocksPastGridLimit {
        block_count_y: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "commit_convolution_history holds convolution kernels of at most {max_kernel_size} taps in registers, not {kernel_size}"
    )]
    CommitConvolutionHistoryKernelLongerThanItsMaximum {
        kernel_size: u32,
        max_kernel_size: u32,
    },
    #[error(
        "derive_delta_rule_inputs_of_one_new_token_per_sequence needs {block_count_y} blocks along y, above the grid limit of {max_grid_block_count_y}"
    )]
    DeriveDeltaRuleInputsBlocksPastGridLimit {
        block_count_y: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "the chunk coefficients read the gates {coefficient_token_gates:?} of {coefficient_value_head_count} value heads, not the gates {derived_token_gates:?} derived for {derived_value_head_count} value heads in the same launch"
    )]
    DeriveDeltaRuleInputsTokenGatesNotDerivedTokenGates {
        coefficient_token_gates: CudaDeviceRegion,
        derived_token_gates: CudaDeviceRegion,
        coefficient_value_head_count: NonZeroU32,
        derived_value_head_count: NonZeroU32,
    },
    #[error(
        "a block convolves one head's query and key channels, twice its {key_dimension} key dimensions, with one channel per thread, but has {channel_thread_count} channel threads"
    )]
    DeriveDeltaRuleInputsQueryAndKeyChannelsOfHeadPastChannelThreadCount {
        key_dimension: NonZeroU32,
        channel_thread_count: u32,
    },
    #[error(
        "the chunk coefficients read rows {coefficient_input_rows:?} of {coefficient_input_row_column_count} columns, not the convolution's outputs {convolution_outputs:?} of {convolution_channel_count} channels"
    )]
    DeriveDeltaRuleInputsChunkCoefficientInputsNotConvolutionOutputs {
        coefficient_input_rows: CudaDeviceRegion,
        convolution_outputs: CudaDeviceRegion,
        coefficient_input_row_column_count: NonZeroU32,
        convolution_channel_count: NonZeroU32,
    },
    #[error(
        "the query and key channels must lead the {channel_count} convolved channels, queries at 0 and keys at {query_key_width}, but they start at {first_query_column} and {first_key_column}"
    )]
    DeriveDeltaRuleInputsQueryAndKeyChannelsNotFirst {
        first_query_column: u32,
        first_key_column: u32,
        query_key_width: u32,
        channel_count: u32,
    },
    #[error(
        "the chunk coefficients read {coefficient_token_count} tokens of {coefficient_sequence_count} sequences, not the convolution's {convolution_token_count} tokens of {convolution_sequence_count} sequences"
    )]
    DeriveDeltaRuleInputsTokenAndSequenceCountNotConvolutionTokenAndSequenceCount {
        coefficient_token_count: NonZeroU32,
        convolution_token_count: NonZeroU32,
        coefficient_sequence_count: NonZeroU32,
        convolution_sequence_count: NonZeroU32,
    },
    #[error(
        "the chunk coefficients read the sequence slots {coefficient_sequence_slots:?}, not the convolution's {convolution_sequence_slots:?}"
    )]
    DeriveDeltaRuleInputsSequenceSlotsNotConvolutionSequenceSlots {
        coefficient_sequence_slots: CudaDeviceRegion,
        convolution_sequence_slots: CudaDeviceRegion,
    },
    #[error(
        "the chunk coefficients read the sequence token counts {coefficient_token_counts:?}, not the convolution's {convolution_token_counts:?}"
    )]
    DeriveDeltaRuleInputsSequenceTokenCountsNotConvolutionSequenceTokenCounts {
        coefficient_token_counts: CudaDeviceRegion,
        convolution_token_counts: CudaDeviceRegion,
    },
    #[error(
        "the chunk coefficients read the sequence token starts {coefficient_token_starts:?}, not the convolution's {convolution_token_starts:?}"
    )]
    DeriveDeltaRuleInputsSequenceTokenStartsNotConvolutionSequenceTokenStarts {
        coefficient_token_starts: CudaDeviceRegion,
        convolution_token_starts: CudaDeviceRegion,
    },
    #[error(
        "normalize_delta_rule_heads_and_derive_chunk_coefficients derives the chunk coefficients of {query_key_head_count} query-key heads, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsQueryKeyHeadsPastGridLimit {
        query_key_head_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "normalize_delta_rule_heads_and_derive_chunk_coefficients multiplies chunk rows in vectors of {floats_per_vector} F32 values, which do not divide the key dimension {key_dimension}"
    )]
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsKeyDimensionNotWholeVectors {
        key_dimension: u32,
        floats_per_vector: usize,
    },
    #[error(
        "normalize_delta_rule_heads_and_derive_chunk_coefficients stages chunk rows of at most {max_key_dimension} key columns, fewer than the key dimension {key_dimension}"
    )]
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsKeyDimensionAboveStagedMax {
        key_dimension: u32,
        max_key_dimension: u32,
    },
    #[error(
        "normalize_delta_rule_heads_and_derive_chunk_coefficients derives the coefficients of each query-key head for a whole group of value heads, but {value_head_count} value heads do not divide among {query_key_head_count} query-key heads"
    )]
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsValueHeadsNotGroupedByQueryKeyHeads {
        value_head_count: u32,
        query_key_head_count: u32,
    },
    #[error(
        "normalize_delta_rule_heads_and_derive_chunk_coefficients stages at most {value_heads_per_query_key_head_capacity} value heads per query-key head, fewer than {value_heads_per_query_key_head}"
    )]
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsValueHeadsPerQueryKeyHeadPastStagingCapacity {
        value_heads_per_query_key_head: u32,
        value_heads_per_query_key_head_capacity: u32,
    },
    #[error("a gated delta rule kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<GatedDeltaRuleKernel>),
    #[error("the gated delta rule kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<GatedDeltaRuleKernel>),
    #[error("the gated delta rule kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<GatedDeltaRuleKernel>),
}
