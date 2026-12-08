use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_forward_pass_builder::cuda_forward_pass_builder_error::CudaForwardPassBuilderError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_step_plan::cuda_step_plan_error::CudaStepPlanError;
use mist_highest_vocabulary_logit_row::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;

#[derive(Debug, Error)]
pub enum CudaBackendError {
    #[error("the host step capacity cannot be derived from the device step capacity")]
    HostStepCapacityNotDerived(#[source] CudaStepPlanError),
    #[error("the batch of a round of the step cannot be built")]
    RoundBatchNotBuilt(#[source] CudaStepPlanError),
    #[error("the step's page assignments cannot be recorded in the sequence slots")]
    SequenceSlotPageAssignmentsNotRecorded(#[source] CudaStepPlanError),
    #[error("the sequence slots cannot be laid out in the workspace")]
    SequenceSlotsNotLaidOut(#[source] CudaStepPlanError),
    #[error("the step cannot be planned")]
    StepNotPlanned(#[source] CudaStepPlanError),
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
    #[error("the readout gather of a round cannot be queued")]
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
    #[error("the launches of the forward pass cannot be built")]
    ForwardPassNotBuilt(#[source] CudaForwardPassBuilderError),
    #[error("a logit projection launch is invalid at the step capacity")]
    LogitProjectionLaunchInvalid(#[source] CudaKernelsError),
    #[error("a readout gather launch is invalid at the step capacity")]
    ReadoutGatherLaunchInvalid(#[source] CudaKernelsError),
    #[error("a readout program launch is invalid at the row capacity of a readout chunk")]
    ReadoutProgramLaunchInvalid(#[source] CudaKernelsError),
    #[error("the kernels of the backend cannot be unloaded")]
    KernelsNotUnloaded(#[source] CudaKernelsError),
    #[error(
        "a step reads out {requested_row_count} logit rows from a backend whose logit readout is disabled and which holds no LM head"
    )]
    LogitReadoutDisabled { requested_row_count: usize },
    #[error("the recurrent state fragment addresses of a sequence slot cannot be written")]
    RecurrentStateFragmentAddressesNotWritten(#[source] CudaDriverError),
    #[error("the KV pages of one recurrent state do not fit u64")]
    KvPagesPerRecurrentStateExceedsU64(#[source] TryFromIntError),
    #[error("a KV page cannot be carved out of the KV page pool")]
    KvPageRegionNotCarved(#[source] CudaMemoryLayoutError),
    #[error("a recurrent state fragment address overflows the device address space")]
    RecurrentStateFragmentAddressOverflow,
    #[error(
        "the recurrent state pages hold no page of ordinal {ordinal_among_recurrent_state_pages}"
    )]
    RecurrentStatePageOrdinalPastAssignment {
        ordinal_among_recurrent_state_pages: u32,
    },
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
        "the readout {request_index} of sequence {sequence_index} was not produced by any round"
    )]
    ReadoutNotProduced {
        sequence_index: usize,
        request_index: usize,
    },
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
        "a round saves {mid_segment_snapshot_count} snapshots inside its segments, past the step's {mid_segment_snapshot_capacity}"
    )]
    RoundMidSegmentSnapshotsPastCapacity {
        mid_segment_snapshot_count: usize,
        mid_segment_snapshot_capacity: NonZeroU32,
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
        "readout instruction {instruction_index} reads the output of instruction {read_instruction_index}, which the program does not hold"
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
    #[error("a recurrent state page cannot be zeroed")]
    RecurrentStatePageNotZeroed(#[source] CudaDriverError),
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
    #[error("a weight upload cannot be encoded from the checkpoint")]
    WeightNotEncoded(#[source] WeightUploadEncoderError),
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
