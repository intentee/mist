use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_model_memory_footprint::model_memory_footprint_error::ModelMemoryFootprintError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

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
    #[error(
        "the cache laid out for the capacity plan takes {laid_out_byte_count} bytes, not the {planned_byte_count} bytes the plan reserves"
    )]
    CacheLayoutDisagreesWithCapacityPlan {
        laid_out_byte_count: u64,
        planned_byte_count: u64,
    },
    #[error("the batch rows of a step do not fit usize")]
    BatchRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("the bytes the capacity plan reserves for the cache overflow 64 bits")]
    CachePlanBytesOverflow,
    #[error("the KV pages of the capacity plan do not fit 32 bits")]
    CapacityPlanKvPagesExceedU32(#[source] TryFromIntError),
    #[error(
        "the capacity plan's {kv_page_count} KV pages of {tokens_per_kv_page} tokens do not fit 32-bit KV slots"
    )]
    CapacityPlanKvSlotsExceedU32 {
        kv_page_count: u32,
        tokens_per_kv_page: u32,
    },
    #[error("the state slots of the capacity plan do not fit 32 bits")]
    CapacityPlanStateSlotsExceedU32(#[source] TryFromIntError),
    #[error("the capacity plan holds no KV pages")]
    CapacityPlanWithoutKvPages,
    #[error("the capacity plan holds no state slots")]
    CapacityPlanWithoutStateSlots,
    #[error("the checkpoint does not hold the tensors of the architecture")]
    CheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the architecture has no decoder layout")]
    DecoderLayoutNotDerivable,
    #[error("the device memory of the backend cannot be laid out")]
    DeviceMemoryNotLaidOut(#[source] CudaMemoryLayoutError),
    #[error("the device of the backend cannot be closed")]
    DeviceNotClosed(#[source] CudaDriverError),
    #[error("a region of the device arena cannot be addressed")]
    DeviceRegionNotAddressable(#[source] CudaDeviceRegionError),
    #[error("{rows} rows of {columns} elements exceed 32-bit element counts")]
    ElementCountExceedsU32 { rows: u32, columns: u32 },
    #[error(
        "the fixed device memory of {fixed_byte_count} bytes is smaller than the checkpoint's {checkpoint_weight_bytes} weight bytes"
    )]
    FixedMemorySmallerThanCheckpointWeights {
        fixed_byte_count: u64,
        checkpoint_weight_bytes: u64,
    },
    #[error("a kernel of the step fails")]
    KernelFailed(#[source] CudaKernelsError),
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
    #[error("the KV page table entries of a step do not fit usize")]
    PageTableEntryCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("a KV page table does not fit 32 bits")]
    KvPageTableLengthExceedsU32(#[source] TryFromIntError),
    #[error("the KV slot of page {kv_page} does not fit 32 bits")]
    KeyValueSlotExceedsU32 { kv_page: u32 },
    #[error(
        "the {max_kv_pages_per_sequence} KV pages of one sequence times {batch_row_capacity} batch rows do not fit 32 bits"
    )]
    PageTableCapacityExceedsU32 {
        max_kv_pages_per_sequence: u64,
        batch_row_capacity: u32,
    },
    #[error(
        "the memory laid out for the capacity plan takes {laid_out_byte_count} bytes, past the {reserved_byte_count} bytes reserved"
    )]
    MemoryPastReservation {
        laid_out_byte_count: u64,
        reserved_byte_count: u64,
    },
    #[error("the memory footprint of the model cannot be computed")]
    MemoryFootprintNotComputable(#[source] ModelMemoryFootprintError),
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
    #[error("a rotary position embedding rotates no pair of dimensions")]
    RotaryPairsAbsent,
    #[error("the round {round_index} of a step holds no tokens")]
    RoundWithoutTokens { round_index: usize },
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
        "the {state_page_count} state pages of a snapshot hold {snapshot_byte_count} bytes, fewer than the {state_slot_byte_count} bytes of a state slot"
    )]
    SnapshotStatePagesHoldLessThanStateSlot {
        state_page_count: usize,
        snapshot_byte_count: usize,
        state_slot_byte_count: usize,
    },
    #[error("the state page {state_page} is outside the {kv_page_count} KV pages")]
    StatePageOutsideCache { state_page: u32, kv_page_count: u32 },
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
    #[error(
        "the step's {page_table_entry_count} KV page table entries exceed its {page_table_entry_capacity} entries"
    )]
    StepPageTableEntriesPastCapacity {
        page_table_entry_count: usize,
        page_table_entry_capacity: usize,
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
    #[error("the token id {token_id} is outside the {embedding_row_count} embedding rows")]
    TokenIdOutsideEmbedding {
        token_id: u32,
        embedding_row_count: u32,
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
