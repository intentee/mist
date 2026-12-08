use std::ffi::c_uint;
use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Debug, Error)]
pub enum CudaKernelsError {
    #[error(
        "accumulate_gptq_block_errors_into_pending_updates folds positions {block_start}..{block_end}, which hold no column"
    )]
    AccumulateGptqBlockErrorsIntoPendingUpdatesBlockEmpty { block_start: u32, block_end: u32 },
    #[error(
        "accumulate_gptq_block_errors_into_pending_updates folds positions {block_start}..{block_end}, outside its {column_count} columns"
    )]
    AccumulateGptqBlockErrorsIntoPendingUpdatesBlockOutsideColumns {
        block_start: u32,
        block_end: u32,
        column_count: u32,
    },
    #[error(
        "the Gram matrix of accumulate_upper_triangle_of_column_gram at device pointer {device_pointer} is not 8-byte aligned for its f64 sums"
    )]
    AccumulateUpperTriangleOfColumnGramGramNotF64Aligned { device_pointer: u64 },
    #[error(
        "accumulate_upper_triangle_of_column_gram accumulates tiles of {tile_columns} columns, so its {column_count} columns must be whole tiles"
    )]
    AccumulateUpperTriangleOfColumnGramColumnsNotWholeTiles {
        column_count: u32,
        tile_columns: u32,
    },
    #[error(
        "the doubles of round_doubles_to_floats at device pointer {device_pointer} are not 8-byte aligned"
    )]
    RoundDoublesToFloatsDoublesNotF64Aligned { device_pointer: u64 },
    #[error(
        "the Cholesky block {block_start}..{block_end} is not a block of at most {block_columns} columns of the {column_count}-column matrix"
    )]
    CholeskyBlockOutsideMatrix {
        block_start: u32,
        block_end: u32,
        column_count: u32,
        block_columns: u32,
    },
    #[error(
        "the Cholesky block ending at column {block_end} leaves no trailing columns to solve or update"
    )]
    CholeskyBlockWithoutTrailingColumns { block_end: u32 },
    #[error(
        "sweep_gptq_column_block sweeps positions {block_start}..{block_end}, which hold no column"
    )]
    SweepGptqColumnBlockEmpty { block_start: u32, block_end: u32 },
    #[error(
        "sweep_gptq_column_block sweeps positions {block_start}..{block_end}, outside its {column_count} columns"
    )]
    SweepGptqColumnBlockOutsideColumns {
        block_start: u32,
        block_end: u32,
        column_count: u32,
    },
    #[error(
        "sweep_gptq_column_block covers {column_count} columns with {scales_per_row} scales of {columns_per_scale} columns per row, which do not cover them"
    )]
    SweepGptqColumnBlockScalesNotCoveringColumns {
        column_count: u32,
        scales_per_row: u32,
        columns_per_scale: u32,
    },
    #[error(
        "a logit chunk of {row_count} rows exceeds the {chunk_row_capacity} rows the logits hold"
    )]
    LogitChunkRowsExceedChunkCapacity {
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("the width of a logit row does not fit usize")]
    LogitRowWidthExceedsUsize(#[source] TryFromIntError),
    #[error("the rows a logit chunk holds do not fit usize")]
    LogitChunkRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("a row count of highest logit rows does not fit usize")]
    HighestLogitRowCountExceedsUsize(#[source] TryFromIntError),
    #[error(
        "{row_count} highest logit rows from chunk row {first_chunk_row} exceed the {chunk_row_capacity} rows the logits hold"
    )]
    HighestLogitRowsExceedChunkCapacity {
        first_chunk_row: usize,
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("highest logit rows lie outside the logits of a chunk")]
    HighestLogitRowsOutsideLogitChunk(#[source] CudaDeviceRegionError),
    #[error("the input column count of the logits does not fit usize")]
    LogitInputColumnCountExceedsUsize(#[source] TryFromIntError),
    #[error("the rows of a logit chunk do not fit usize")]
    LogitChunkRowCountExceedsUsize(#[source] TryFromIntError),
    #[error("a logit chunk reads rows outside its input rows")]
    LogitChunkOutsideInputRows(#[source] CudaDeviceRegionError),
    #[error(
        "the readout gather's {readout_row_count} gathered rows exceed the step capacity of {readout_row_capacity} the launch list was validated at"
    )]
    ReadoutGatherReadoutRowsExceedStepCapacity {
        readout_row_count: NonZeroU32,
        readout_row_capacity: NonZeroU32,
    },
    #[error(
        "the readout program's chunk of {chunk_row_count} rows exceeds the {chunk_row_capacity} rows its planes hold"
    )]
    ReadoutProgramChunkRowsExceedChunkCapacity {
        chunk_row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error(
        "the readout gather's {final_hidden_row_count} final hidden rows exceed the step capacity of {final_hidden_row_capacity} the launch list was validated at"
    )]
    ReadoutGatherFinalHiddenRowsExceedStepCapacity {
        final_hidden_row_count: NonZeroU32,
        final_hidden_row_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {sequence_count} sequences exceed the step capacity of {sequence_capacity} the launch list was validated at"
    )]
    ForwardPassSequencesExceedStepCapacity {
        sequence_count: NonZeroU32,
        sequence_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {attention_key_split_thread_blocks_per_token} attention key splits per token exceed the step capacity of {attention_key_split_thread_blocks_per_token_capacity} the launch list was validated at"
    )]
    ForwardPassAttentionKeySplitThreadBlocksPerTokenExceedStepCapacity {
        attention_key_split_thread_blocks_per_token: NonZeroU32,
        attention_key_split_thread_blocks_per_token_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {attention_query_tile_count} attention query tiles exceed the step capacity of {attention_query_tile_capacity} the launch list was validated at"
    )]
    ForwardPassAttentionQueryTilesExceedStepCapacity {
        attention_query_tile_count: NonZeroU32,
        attention_query_tile_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {delta_rule_chunk_count} delta-rule chunks exceed the step capacity of {delta_rule_chunk_capacity} the launch list was validated at"
    )]
    ForwardPassDeltaRuleChunksExceedStepCapacity {
        delta_rule_chunk_count: NonZeroU32,
        delta_rule_chunk_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {convolution_token_chunk_count} convolution token chunks exceed the step capacity of {convolution_token_chunk_capacity} the launch list was validated at"
    )]
    ForwardPassConvolutionTokenChunksExceedStepCapacity {
        convolution_token_chunk_count: NonZeroU32,
        convolution_token_chunk_capacity: NonZeroU32,
    },
    #[error(
        "the forward pass's {token_count} tokens exceed the step capacity of {token_capacity} the launch list was validated at"
    )]
    ForwardPassTokensExceedStepCapacity {
        token_count: NonZeroU32,
        token_capacity: NonZeroU32,
    },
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
        "{kernel:?} reads whole k groups of {k_group_input_columns} input columns, which do not divide {input_column_count} input columns"
    )]
    Nvfp4MmaInputColumnsNotWholeKGroups {
        kernel: CudaKernel,
        input_column_count: u32,
        k_group_input_columns: u32,
    },
    #[error(
        "the expert kernels route {experts_per_token} of {expert_count} experts per token, but hold at most {max_experts_per_token} of {max_expert_count}"
    )]
    ExpertRoutingPastKernelLimits {
        expert_count: u32,
        experts_per_token: u32,
        max_expert_count: u32,
        max_experts_per_token: u32,
    },
    #[error("the primary context of the device cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
    #[error("the resident thread capacity of the device cannot be queried")]
    ResidentThreadCapacityNotQueried(#[source] CudaDriverError),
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
        "derive_rotary_cosines_and_sines needs one thread per rotated pair, but {rotated_pair_count} pairs pass the block limit of {max_threads_per_block} threads"
    )]
    DeriveRotaryCosinesAndSinesRotatedPairsPastBlockLimit {
        rotated_pair_count: u32,
        max_threads_per_block: u32,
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
        argument: KernelBufferArgument,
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
        "{byte_count} bytes of highest vocabulary logits are not whole rows of the kernel's output"
    )]
    HighestVocabularyLogitBytesNotWholeRows { byte_count: usize },
    #[error("the {kernel:?} kernel is not among the loaded kernels")]
    KernelAbsentFromLoadedKernels { kernel: CudaKernel },
    #[error(
        "a listed launch names geometry {geometry_index}, which the round's planned launches do not hold"
    )]
    LaunchGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error(
        "listed delta-rule input launches name geometry {geometry_index}, which the round's planned launches do not hold"
    )]
    DeltaRuleInputGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("the {buffer:?} buffer needs a byte count that overflows usize")]
    KernelBufferRequiredByteCountOverflow { buffer: KernelBufferArgument },
    #[error(
        "an add_rms_norm_rows block holds at most {max_column_count} columns of a row, fewer than the row's {column_count}"
    )]
    AddRmsNormRowsColumnsPastBlockCapacity {
        column_count: u32,
        max_column_count: u32,
    },
    #[error(
        "the NVFP4 row bytes of add_rms_norm_and_quantize_nvfp4_rows are of {row_bytes_column_count} columns, not the normalized rows' {norm_column_count}"
    )]
    AddRmsNormAndQuantizeNvfp4RowBytesNotOfNormColumns {
        norm_column_count: NonZeroU32,
        row_bytes_column_count: NonZeroU32,
    },
    #[error(
        "the {buffer:?} buffer needs {required_byte_count} bytes, but its allocation holds {allocation_byte_count}"
    )]
    KernelBufferTooSmall {
        buffer: KernelBufferArgument,
        required_byte_count: usize,
        allocation_byte_count: usize,
    },
    #[error(
        "swiglu_and_quantize_nvfp4_grouped_rows loads whole vectors and stores whole code vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned { argument: KernelBufferArgument },
    #[error(
        "swiglu_and_quantize_nvfp4_rows loads whole vectors and stores whole code vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned { argument: KernelBufferArgument },
    #[error(
        "swiglu_rows needs {column_block_count} blocks of columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    SwigluRowsColumnBlocksPastGridLimit {
        column_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "swiglu_rows loads {columns_per_vector} columns at a time, so its {column_count} columns must be a whole number of such vectors"
    )]
    SwigluRowsColumnCountNotWholeVectors {
        column_count: u32,
        columns_per_vector: u32,
    },
    #[error(
        "swiglu_rows loads whole vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluRowsArgumentNotVectorAligned { argument: KernelBufferArgument },
    #[error(
        "quantize_fp8_e4m3_token_rows loads {columns_per_vector} columns at a time, so its {column_count} columns must be a whole number of such vectors"
    )]
    QuantizeFp8E4m3TokenRowsColumnCountNotWholeVectors {
        column_count: u32,
        columns_per_vector: u32,
    },
    #[error(
        "a quantize_fp8_e4m3_token_rows block holds at most {max_column_count} columns of a row, fewer than the row's {column_count}"
    )]
    QuantizeFp8E4m3TokenRowsColumnsPastThreadBlockCapacity {
        column_count: u32,
        max_column_count: u32,
    },
    #[error(
        "quantize_fp8_e4m3_token_rows loads and stores whole vectors, so {argument:?} must start, and its rows must fall, on vector boundaries"
    )]
    QuantizeFp8E4m3TokenRowsArgumentNotVectorAligned { argument: KernelBufferArgument },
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
        "an NVFP4 expert projection shares each accumulator scale among {output_columns_per_accumulator_scale} of its {output_column_count} output columns, which is not a whole number of tiles of {tile_column_count} columns dividing them"
    )]
    Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
        output_columns_per_accumulator_scale: u32,
        output_column_count: u32,
        tile_column_count: u32,
    },
    #[error(
        "{argument:?} reads {column_count} columns from column {first_column}, past the {row_column_count} columns of each token row"
    )]
    TokenRowColumnsPastRowEnd {
        argument: KernelBufferArgument,
        first_column: u32,
        column_count: u64,
        row_column_count: NonZeroU32,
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
    #[error(
        "{kernel:?} needs {output_column_block_count} blocks of output columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    ProjectionOutputColumnBlocksPastGridLimit {
        kernel: CudaKernel,
        output_column_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "the operands of {kernel:?} are not 16-byte aligned rows, which its tensor-core tiles stage"
    )]
    MmaOperandsNotVectorAligned { kernel: CudaKernel },
    #[error(
        "{row_count} token rows of {column_count} columns hold more NVFP4 blocks than u32 counts"
    )]
    Nvfp4QuantizationBlockCountExceedsU32 { row_count: u32, column_count: u32 },
    #[error("the token rows NVFP4 quantization reads or writes are not 16-byte aligned")]
    Nvfp4QuantizationRowsNotVectorAligned,
    #[error("the {kernel:?} function is not in its module: CUDA status {}", .status.code)]
    KernelFunctionNotFound {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error("a tensor map of {layout:?} cannot be encoded: CUDA status {}", .status.code)]
    TensorMapNotEncoded {
        layout: TensorMapLayout,
        status: CudaStatus,
    },
    #[error("a tensor map region's byte count does not fit 64 bits")]
    TensorMapRegionByteCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "the BF16 rows of a paired projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    PairedBf16RowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a linear projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    LinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a split-output projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    SplitOutputLinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 linear projection tiles staged by TMA were launched without their tensor maps"
    )]
    LinearRowsTensorMapsAbsent,
    #[error(
        "the BF16 split-output projection tiles staged by TMA were launched without their tensor maps"
    )]
    SplitOutputLinearRowsTensorMapsAbsent,
    #[error("the NVFP4 projection tiles staged by TMA were launched without their tensor maps")]
    Nvfp4LinearTensorMapsAbsent,
    #[error("the {kernel:?} module has no dynamic shared memory size symbol: CUDA status {}", .status.code)]
    DynamicSharedMemoryBytesSymbolNotFound {
        kernel: CudaKernel,
        status: CudaStatus,
    },
    #[error(
        "the dynamic shared memory size symbol of the {kernel:?} module is stored in {symbol_storage_byte_count} bytes, not in the {expected_symbol_storage_byte_count} bytes of one size"
    )]
    DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
        kernel: CudaKernel,
        symbol_storage_byte_count: usize,
        expected_symbol_storage_byte_count: usize,
    },
    #[error("the dynamic_shared_memory_bytes symbol of a kernel module cannot be read")]
    DynamicSharedMemoryBytesNotRead(#[source] CudaDriverError),
    #[error(
        "the dynamic shared memory size of {bytes} bytes of the {kernel:?} module does not fit a driver attribute value"
    )]
    DynamicSharedMemoryBytesNotRepresentableAsAttributeValue { kernel: CudaKernel, bytes: c_uint },
    #[error(
        "the {kernel:?} function cannot be allowed {bytes} bytes of dynamic shared memory: CUDA status {}",
        .status.code
    )]
    DynamicSharedMemoryLimitNotRaised {
        kernel: CudaKernel,
        bytes: c_uint,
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
    #[error("the queued kernels did not complete: CUDA status {}", .status.code)]
    QueuedKernelsNotCompleted { status: CudaStatus },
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
