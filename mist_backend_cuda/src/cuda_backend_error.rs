use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_highest_vocabulary_logit_row::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum CudaBackendError {
    #[error("the device arena of {arena_byte_count} bytes cannot be allocated")]
    ArenaNotAllocated {
        arena_byte_count: usize,
        #[source]
        source: CudaDriverError,
    },
    #[error("the device arena cannot be freed")]
    ArenaNotFreed(#[source] CudaDriverError),
    #[error("the byte count of the device arena does not fit usize")]
    ArenaByteCountExceedsUsize(#[source] TryFromIntError),
    #[error("the byte count of the device arena does not fit 64 bits")]
    ArenaByteCountExceedsU64(#[source] TryFromIntError),
    #[error("the batch rows of a step do not fit usize")]
    BatchRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error(
        "calibration statistics need the BF16 rows of every projection input, but an NVFP4 down projection reads its input quantized"
    )]
    CalibrationStatisticsUnsupportedAtNvfp4DownProjectionInput,
    #[error(
        "calibration statistics of a mixture of experts are not collected: its experts read token rows grouped by expert"
    )]
    CalibrationStatisticsUnsupportedForMixtureOfExperts,
    #[error("the device budget cannot hold the backend's fixed costs and one page-long request")]
    CapacityNotPlanned(#[source] CapacityPlanError),
    #[error("the KV pages of the capacity plan do not fit 32 bits")]
    CapacityPlanKvPagesExceedU32(#[source] TryFromIntError),
    #[error("the capacity plan holds no KV pages")]
    CapacityPlanWithoutKvPages,
    #[error("the device memory of the backend cannot be laid out")]
    DeviceMemoryNotLaidOut(#[source] CudaMemoryLayoutError),
    #[error("the device of the backend cannot be closed")]
    DeviceNotClosed(#[source] CudaDriverError),
    #[error("the forward pass of a round cannot be queued")]
    ForwardPassNotEnqueued(#[source] CudaKernelsError),
    #[error(
        "the forward pass purpose lays out memory as {needed_layout_scope:?}, but the backend is loaded as {loaded_layout_scope:?}"
    )]
    ForwardPassPurposeNeedsOtherLayoutScope {
        loaded_layout_scope: CudaLayoutScope,
        needed_layout_scope: CudaLayoutScope,
    },
    #[error("the readout gather of a step fails")]
    ReadoutGatherFailed(#[source] CudaKernelsError),
    #[error("the readout program of a step fails")]
    ReadoutProgramFailed(#[source] CudaKernelsError),
    #[error("a logit chunk of a step fails")]
    LogitChunkFailed(#[source] CudaKernelsError),
    #[error("the highest vocabulary logits of a logit chunk cannot be found")]
    HighestVocabularyLogitRowsFailed(#[source] CudaKernelsError),
    #[error("the highest logit rows of a logit chunk do not fit u32")]
    HighestLogitRowCountExceedsU32(#[source] TryFromIntError),
    #[error("the highest vocabulary logits read from the device cannot be decoded")]
    HighestLogitsNotDecodable(#[source] HighestVocabularyLogitRowError),
    #[error(
        "readout {request_index} of sequence {sequence_index} has no logit of a vocabulary token"
    )]
    RowHoldingNoVocabularyLogit {
        sequence_index: usize,
        request_index: usize,
    },
    #[error("the vocabulary's token bits cannot be uploaded to the device")]
    VocabularyTokenBitsNotUploaded(#[source] CudaDriverError),
    #[error("a kernel launch of the forward pass is invalid at the step capacity")]
    KernelLaunchInvalidAtStepCapacity(#[source] CudaKernelsError),
    #[error("the sequences of a round do not fit 32 bits")]
    RoundSequenceCountExceedsU32(#[source] TryFromIntError),
    #[error("the attention query tiles of a round do not fit 32 bits")]
    RoundAttentionQueryTileCountExceedsU32(#[source] TryFromIntError),
    #[error("the delta-rule chunks of a round do not fit 32 bits")]
    RoundDeltaRuleChunkCountExceedsU32(#[source] TryFromIntError),
    #[error("the convolution token chunks of a round do not fit 32 bits")]
    RoundConvolutionTokenChunkCountExceedsU32(#[source] TryFromIntError),
    #[error("the kernels of the backend cannot be unloaded")]
    KernelsNotUnloaded(#[source] CudaKernelsError),
    #[error(
        "the KV page {kv_page} of sequence slot {sequence_slot} is outside the {kv_page_count} KV pages"
    )]
    KvPageOutsideCache {
        sequence_slot: u32,
        kv_page: u32,
        kv_page_count: u32,
    },
    #[error(
        "the KV page table of sequence slot {sequence_slot} has {kv_page_table_length} pages, too few for position {position}"
    )]
    KvPageTableTooShort {
        sequence_slot: u32,
        kv_page_table_length: usize,
        position: u32,
    },
    #[error("the KV pages of one sequence do not fit usize")]
    MaxKvPagesPerSequenceExceedsUsize(#[source] TryFromIntError),
    #[error("the KV page table index of a token position does not fit usize")]
    PageTableIndexExceedsUsize(#[source] TryFromIntError),
    #[error(
        "a step reads out {requested_row_count} logit rows from a backend whose logit readout is disabled and which holds no LM head"
    )]
    LogitReadoutDisabled { requested_row_count: usize },
    #[error("sequence slot {sequence_slot} has no KV page table assigned to keep resident")]
    SequencePagesNotResident { sequence_slot: u32 },
    #[error(
        "the KV page table assigned to sequence slot {sequence_slot} has {kv_page_table_length} pages, more than the {max_kv_pages_per_sequence} pages of one sequence"
    )]
    KvPageTableLongerThanMaxKvPagesPerSequence {
        sequence_slot: u32,
        kv_page_table_length: usize,
        max_kv_pages_per_sequence: usize,
    },
    #[error("the KV page table offset of sequence slot {sequence_slot} does not fit 32 bits")]
    KvPageTableOffsetExceedsU32 { sequence_slot: u32 },
    #[error("the KV page table rows of the sequence slots have a byte range past usize")]
    KvPageTableRegionByteCountOverflow,
    #[error(
        "sequence slot {sequence_slot} is assigned {assigned_page_count} recurrent state pages, but one recurrent state occupies {kv_pages_per_recurrent_state}"
    )]
    RecurrentStatePageCountDiffersFromLayout {
        sequence_slot: u32,
        assigned_page_count: usize,
        kv_pages_per_recurrent_state: usize,
    },
    #[error("the recurrent state fragment addresses of a sequence slot cannot be written")]
    RecurrentStateFragmentAddressesNotWritten(#[source] CudaDriverError),
    #[error(
        "the recurrent state fragment address rows of the sequence slots have a byte range past usize"
    )]
    RecurrentStateFragmentAddressRowOverflow,
    #[error(
        "the recurrent state fragment address row of a sequence slot cannot be carved out of the workspace"
    )]
    RecurrentStateFragmentAddressRowNotCarved(#[source] CudaDeviceRegionError),
    #[error("the recurrent state fragments of one sequence cannot be numbered with u32")]
    RecurrentStateFragmentCountExceedsU32(#[source] TryFromIntError),
    #[error(
        "the recurrent state page {recurrent_state_page} of sequence slot {sequence_slot} is outside the {kv_page_count} KV pages"
    )]
    RecurrentStatePageOutsideCache {
        sequence_slot: u32,
        recurrent_state_page: u32,
        kv_page_count: u32,
    },
    #[error("a decoder with gated DeltaNet layers lays out no recurrent state fragment")]
    DeltaNetDecoderWithoutRecurrentStateFragments,
    #[error(
        "the decay input rows after the beta input rows cannot be carved out of the token gate input region"
    )]
    DecayInputRowsNotCarvedAfterBetaInputRows(#[source] CudaDeviceRegionError),
    #[error("the KV pages of one recurrent state do not fit u64")]
    KvPagesPerRecurrentStateExceedsU64(#[source] TryFromIntError),
    #[error("a sequence slot does not fit usize")]
    SequenceSlotExceedsUsize(#[source] TryFromIntError),
    #[error("a KV page cannot be carved out of the KV page pool")]
    KvPageRegionNotCarved(#[source] CudaMemoryLayoutError),
    #[error("a recurrent state fragment address overflows the device address space")]
    RecurrentStateFragmentAddressOverflow,
    #[error(
        "the recurrent state of a sequence slot holds no page of ordinal {ordinal_among_recurrent_state_pages}"
    )]
    RecurrentStatePageOrdinalPastAssignment {
        ordinal_among_recurrent_state_pages: u32,
    },
    #[error(
        "a sequence slot's KV page table region cannot be carved from the resident KV page tables"
    )]
    KvPageTableRegionNotCarved(#[source] CudaDeviceRegionError),
    #[error("an assigned KV page table cannot be written to the device")]
    KvPageTableNotWritten(#[source] CudaDriverError),
    #[error(
        "the {max_kv_pages_per_sequence} KV pages of one sequence times {batch_row_capacity} batch rows do not fit 32 bits"
    )]
    KvPageTableEntryCountExceedsU32 {
        max_kv_pages_per_sequence: NonZeroU32,
        batch_row_capacity: NonZeroU32,
    },
    #[error("the KV pages of one sequence of the maximum context do not fit 32 bits")]
    MaxKvPagesPerSequenceExceedsU32(#[source] TryFromIntError),
    #[error("the maximum context of the model fills no KV page")]
    ZeroMaxContextTokens,
    #[error(
        "the memory laid out for the capacity plan takes {laid_out_byte_count} bytes, past the {reserved_byte_count} bytes reserved"
    )]
    LaidOutMemoryExceedsReservation {
        laid_out_byte_count: u64,
        reserved_byte_count: u64,
    },
    #[error(
        "the new token offset {new_token_offset} is outside the {new_token_count} new tokens of sequence slot {sequence_slot}"
    )]
    NewTokenOffsetOutsideNewTokens {
        sequence_slot: u32,
        new_token_offset: u32,
        new_token_count: u32,
    },
    #[error("the new tokens of a sequence do not fit 32 bits")]
    NewTokenCountExceedsU32(#[source] TryFromIntError),
    #[error(
        "the readout {request_index} of sequence {sequence_index} was not produced by any round"
    )]
    ReadoutNotProduced {
        sequence_index: usize,
        request_index: usize,
    },
    #[error("the round {round_index} of a step holds no tokens")]
    RoundWithoutTokens { round_index: usize },
    #[error("the width a readout program returns does not fit usize")]
    ReadoutReturnedWidthExceedsUsize(#[source] TryFromIntError),
    #[error("a chunk of logit readouts holds no rows")]
    ReadoutChunkEmpty,
    #[error("the rows of a chunk of logit readouts do not fit 32 bits")]
    ReadoutChunkRowsExceedU32(#[source] TryFromIntError),
    #[error("the readouts of a round do not fit 32 bits")]
    ReadoutCountExceedsU32(#[source] TryFromIntError),
    #[error("the bytes read back for a readout are not values of its format")]
    ReadoutBytesNotDecodable,
    #[error("a width of the decoder does not fit usize")]
    WidthExceedsUsize(#[source] TryFromIntError),
    #[error("the readout rows of a step cannot be read from the device")]
    ReadoutNotRead(#[source] CudaDriverError),
    #[error("the work queued before a readout download did not complete")]
    WorkQueuedBeforeReadoutDownloadNotCompleted(#[source] CudaKernelsError),
    #[error("the work queued up to the end of a round did not complete")]
    RoundWorkNotCompleted(#[source] CudaKernelsError),
    #[error(
        "sequence slot {sequence_slot} has a segment ending at new token offset {segment_end}, not after its first new token offset {first_new_token_offset}"
    )]
    SequenceSegmentWithoutTokens {
        sequence_slot: u32,
        first_new_token_offset: u32,
        segment_end: u32,
    },
    #[error(
        "a round saves {mid_segment_snapshot_count} snapshots inside its segments, past the step's {mid_segment_snapshot_capacity}"
    )]
    RoundMidSegmentSnapshotsPastCapacity {
        mid_segment_snapshot_count: usize,
        mid_segment_snapshot_capacity: NonZeroU32,
    },
    #[error(
        "the snapshot of {snapshot_token_count} tokens is outside the step of sequence slot {sequence_slot}, which holds positions {first_new_token_position} to {first_new_token_position} + {new_token_count}"
    )]
    SnapshotTokenCountOutsideStep {
        sequence_slot: u32,
        snapshot_token_count: u32,
        first_new_token_position: u32,
        new_token_count: u32,
    },
    #[error(
        "a snapshot holds {snapshot_kv_page_count} pages, but one recurrent state occupies {kv_pages_per_recurrent_state}"
    )]
    SnapshotPageCountDiffersFromRecurrentState {
        snapshot_kv_page_count: usize,
        kv_pages_per_recurrent_state: usize,
    },
    #[error("the state page {snapshot_kv_page} is outside the {kv_page_count} KV pages")]
    SnapshotKvPageOutsideCache {
        snapshot_kv_page: u32,
        kv_page_count: u32,
    },
    #[error(
        "readout instruction {instruction_index} projects the BF16 final hidden states, which the readout kernels do not take"
    )]
    ReadoutAffineOfFinalHiddenStateUnsupported { instruction_index: usize },
    #[error("a readout chunk cannot be carved from its rows")]
    ReadoutChunkNotCarved(#[source] CudaDeviceRegionError),
    #[error("a readout chunk cannot be copied to the readout program's input rows")]
    ReadoutChunkNotCopied(#[source] CudaDriverError),
    #[error("the readout program's chunk row capacity does not fit usize")]
    ReadoutChunkRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("a returned readout plane's width does not fit usize")]
    ReadoutPlaneWidthExceedsUsize(#[source] TryFromIntError),
    #[error(
        "readout instruction {instruction_index} reads the output of instruction {read_instruction_index}, which it does not follow"
    )]
    ReadoutInstructionReadsUnwrittenPlane {
        instruction_index: usize,
        read_instruction_index: usize,
    },
    #[error("recurrent state cannot be copied within the device")]
    StateNotCopied(#[source] CudaDriverError),
    #[error(
        "the arena starts at {arena_device_pointer:#x}, not at {backend_state_arena_device_pointer:#x} where the reloaded backend state was laid out"
    )]
    ArenaNotWhereBackendStateWasLaidOut {
        arena_device_pointer: u64,
        backend_state_arena_device_pointer: u64,
    },
    #[error("the fold counters of the attention key splits cannot be zeroed")]
    AttentionKeySplitFoldCountersNotZeroed(#[source] CudaDriverError),
    #[error("a sequence slot cannot be zeroed")]
    RecurrentStatePageNotZeroed(#[source] CudaDriverError),
    #[error(
        "the sequence slot {sequence_slot} is outside the {sequence_slot_count} sequence slots"
    )]
    SequenceSlotOutsideBackend {
        sequence_slot: u32,
        sequence_slot_count: usize,
    },
    #[error("the sequence slot {sequence_slot} is scheduled twice in one step")]
    SequenceSlotScheduledTwice { sequence_slot: u32 },
    #[error("the step metadata cannot be written to the device")]
    StepMetadataNotWritten(#[source] CudaDriverError),
    #[error(
        "{value_byte_count} bytes of step metadata exceed the region of {region_byte_count} bytes at offset {region_offset} of the metadata span"
    )]
    StepMetadataPastItsRegion {
        region_offset: usize,
        value_byte_count: usize,
        region_byte_count: usize,
    },
    #[error(
        "{value_byte_count} bytes of step metadata at offset {region_offset} go past the metadata span of {span_byte_count} bytes"
    )]
    StepMetadataRegionPastItsSpan {
        region_offset: usize,
        value_byte_count: usize,
        span_byte_count: usize,
    },
    #[error("the step's {sequence_count} sequences exceed the {batch_row_capacity} batch rows")]
    StepSequencesPastBatchRows {
        sequence_count: usize,
        batch_row_capacity: NonZeroUsize,
    },
    #[error("the token budget of a step does not fit usize")]
    StepTokenBudgetExceedsUsize(#[source] TryFromIntError),
    #[error("the step's {token_count} new tokens exceed the {token_budget}-token budget")]
    StepTokensPastBudget {
        token_count: usize,
        token_budget: usize,
    },
    #[error(
        "a position of sequence slot {sequence_slot} past {first_new_token_position} does not fit 32 bits"
    )]
    TokenPositionExceedsU32 {
        sequence_slot: u32,
        first_new_token_position: u32,
    },
    #[error("a weight tensor the layout uploads is not in the checkpoint")]
    WeightTensorMissing(#[source] SafetensorsCheckpointError),
    #[error("a weight tensor cannot be read")]
    WeightTensorNotReadable(#[source] SafetensorsCheckpointError),
    #[error("the bytes of the weight tensor {tensor_name} are not values of its dtype")]
    WeightBytesNotDecodable { tensor_name: String },
    #[error(
        "the NVFP4 input global scale {input_global_scale_tensor_name} is not encoded before the accumulator scale of the weight global scale {weight_global_scale_tensor_name}, which divides by it"
    )]
    Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale {
        input_global_scale_tensor_name: String,
        weight_global_scale_tensor_name: String,
    },
    #[error(
        "the NVFP4 input global scale in {tensor_names:?} gives the input scales {input_global_scale:?}, which are not both positive and finite"
    )]
    Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite {
        tensor_names: Vec<String>,
        input_global_scale: Nvfp4InputGlobalScale,
    },
    #[error(
        "the NVFP4 projections sharing one input declare the input global scales {values:?} in {tensor_names:?}, which differ"
    )]
    Nvfp4InputGlobalScalesDiffer {
        tensor_names: Vec<String>,
        values: Vec<f32>,
    },
    #[error("the weight tensor {tensor_name} holds values that BF16 cannot represent exactly")]
    WeightNotExactInBf16 { tensor_name: String },
    #[error(
        "the rows {first_row} to {first_row} + {row_count} of {tensor_name} lie outside the tensor"
    )]
    WeightRowsOutsideTensor {
        tensor_name: String,
        first_row: u32,
        row_count: u32,
    },
    #[error(
        "the upload {upload_source:?} encodes {upload_byte_count} bytes for a region of {region_byte_count} bytes"
    )]
    WeightUploadSizeMismatch {
        upload_source: WeightUploadSource,
        upload_byte_count: usize,
        region_byte_count: usize,
    },
    #[error("a weight cannot be written to the device")]
    WeightNotWritten(#[source] CudaDriverError),
}
