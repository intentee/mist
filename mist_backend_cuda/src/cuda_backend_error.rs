use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_highest_vocabulary_logit_row::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;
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
    #[error("not even one batch row fits beside one full-context sequence")]
    NoBatchRowFits(#[source] CapacityPlanError),
    #[error("the KV pages of the capacity plan do not fit 32 bits")]
    CapacityPlanKvPagesExceedU32(#[source] TryFromIntError),
    #[error(
        "the capacity plan's {kv_page_count} KV pages of {tokens_per_kv_page} tokens do not fit 32-bit KV cells"
    )]
    CapacityPlanKvCellsExceedU32 {
        kv_page_count: u32,
        tokens_per_kv_page: u32,
    },
    #[error("the state slots of the capacity plan do not fit 32 bits")]
    CapacityPlanStateSlotsExceedU32(#[source] TryFromIntError),
    #[error("the capacity plan holds no KV pages")]
    CapacityPlanWithoutKvPages,
    #[error("the capacity plan holds no state slots")]
    CapacityPlanWithoutStateSlots,
    #[error("the architecture has no decoder layout")]
    DecoderLayoutNotDerivable,
    #[error("the device memory of the backend cannot be laid out")]
    DeviceMemoryNotLaidOut(#[source] CudaMemoryLayoutError),
    #[error("the device of the backend cannot be closed")]
    DeviceNotClosed(#[source] CudaDriverError),
    #[error("a region of the device arena cannot be addressed")]
    DeviceRegionNotAddressable(#[source] CudaDeviceRegionError),
    #[error("the forward pass of a step fails")]
    ForwardPassFailed(#[source] CudaKernelsError),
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
    #[error("the kernels of the backend cannot be unloaded")]
    KernelsNotUnloaded(#[source] CudaKernelsError),
    #[error(
        "the KV page {kv_page} of state slot {state_slot} is outside the {kv_page_count} KV pages"
    )]
    KvPageOutsideCache {
        state_slot: u32,
        kv_page: u32,
        kv_page_count: u32,
    },
    #[error(
        "the KV page table of state slot {state_slot} has {kv_page_table_length} pages, too few for position {position}"
    )]
    KvPageTableTooShort {
        state_slot: u32,
        kv_page_table_length: usize,
        position: u32,
    },
    #[error("the KV pages of the decoder hold no bytes, because it has no attention layer")]
    DecoderWithoutFullAttentionLayers,
    #[error("the KV pages of one sequence do not fit usize")]
    MaxKvPagesPerSequenceExceedsUsize(#[source] TryFromIntError),
    #[error("the KV page table index of a token position does not fit usize")]
    PageTableIndexExceedsUsize(#[source] TryFromIntError),
    #[error(
        "a step reads out {requested_row_count} logit rows from a backend whose logit readout is disabled and which holds no LM head"
    )]
    LogitReadoutDisabled { requested_row_count: usize },
    #[error("state slot {state_slot} has no KV page table assigned to keep resident")]
    KvPageTableNotResident { state_slot: u32 },
    #[error(
        "the KV page table assigned to state slot {state_slot} has {kv_page_table_length} pages, more than the {max_kv_pages_per_sequence} pages of one sequence"
    )]
    KvPageTableLongerThanMaxKvPagesPerSequence {
        state_slot: u32,
        kv_page_table_length: usize,
        max_kv_pages_per_sequence: usize,
    },
    #[error("the KV page table offset of state slot {state_slot} does not fit 32 bits")]
    KvPageTableOffsetExceedsU32 { state_slot: u32 },
    #[error("the KV page table region of state slot {state_slot} has a byte range past usize")]
    KvPageTableRegionByteCountOverflow { state_slot: u32 },
    #[error(
        "a state slot's KV page table region cannot be carved from the resident KV page tables"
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
        "the new token offset {new_token_offset} is outside the {new_token_count} new tokens of state slot {state_slot}"
    )]
    NewTokenOffsetOutsideNewTokens {
        state_slot: u32,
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
    #[error("the bytes of one KV page do not fit usize")]
    BytesPerKvPageExceedsUsize(#[source] TryFromIntError),
    #[error("a state page does not fit usize")]
    SnapshotKvPageExceedsUsize(#[source] TryFromIntError),
    #[error("the bytes of one state slot do not fit usize")]
    BytesPerStateSlotExceedsUsize(#[source] TryFromIntError),
    #[error("the readout rows of a step cannot be read from the device")]
    ReadoutNotRead(#[source] CudaDriverError),
    #[error(
        "the snapshot of {snapshot_token_count} tokens is outside the step of state slot {state_slot}, which holds positions {first_new_token_position} to {first_new_token_position} + {new_token_count}"
    )]
    SnapshotTokenCountOutsideStep {
        state_slot: u32,
        snapshot_token_count: u32,
        first_new_token_position: u32,
        new_token_count: u32,
    },
    #[error(
        "the {snapshot_kv_page_count} state pages of a snapshot hold {snapshot_byte_count} bytes, fewer than the {bytes_per_state_slot} bytes of a state slot"
    )]
    SnapshotKvPagesHoldLessThanStateSlot {
        snapshot_kv_page_count: usize,
        snapshot_byte_count: usize,
        bytes_per_state_slot: usize,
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
    #[error("the remainder of a recurrent state fragment cannot be carved after a partial copy")]
    StateCopyRemainderNotCarved(#[source] CudaMemoryLayoutError),
    #[error("recurrent state cannot be copied within the device")]
    StateNotCopied(#[source] CudaDriverError),
    #[error("a state slot cannot be zeroed")]
    StateSlotNotZeroed(#[source] CudaDriverError),
    #[error("the state slot {state_slot} is outside the {state_slot_count} state slots")]
    StateSlotOutsideBackend {
        state_slot: u32,
        state_slot_count: u32,
    },
    #[error("the state slot {state_slot} is scheduled twice in one step")]
    StateSlotScheduledTwice { state_slot: u32 },
    #[error("the step metadata cannot be written to the device")]
    StepMetadataNotWritten(#[source] CudaDriverError),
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
        "a position of state slot {state_slot} past {first_new_token_position} does not fit 32 bits"
    )]
    TokenPositionExceedsU32 {
        state_slot: u32,
        first_new_token_position: u32,
    },
    #[error(
        "the checkpoints hold {tensor_count} weight tensors but only {distinct_tensor_count} distinct names"
    )]
    WeightTensorsRepeatedAcrossCheckpoints {
        tensor_count: usize,
        distinct_tensor_count: usize,
    },
    #[error("the weight tensor {tensor_name} is not in the checkpoint")]
    WeightTensorMissing { tensor_name: String },
    #[error("a weight tensor cannot be read")]
    WeightTensorNotReadable(#[source] SafetensorsCheckpointError),
    #[error("the bytes of the weight tensor {tensor_name} are not values of its dtype")]
    WeightBytesNotDecodable { tensor_name: String },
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
