use std::num::NonZeroUsize;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;

use crate::step_metadata_region::StepMetadataRegion;

#[derive(Debug, Error)]
pub enum CudaStepPlanError {
    #[error("the batch rows of a step do not fit usize")]
    BatchRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("the sequences of a round do not fit 32 bits")]
    RoundSequenceCountExceedsU32(#[source] TryFromIntError),
    #[error("the attention query tiles of a round do not fit 32 bits")]
    RoundAttentionQueryTileCountExceedsU32(#[source] TryFromIntError),
    #[error("the delta-rule chunks of a round do not fit 32 bits")]
    RoundDeltaRuleChunkCountExceedsU32(#[source] TryFromIntError),
    #[error("the convolution token chunks of a round do not fit 32 bits")]
    RoundConvolutionTokenChunkCountExceedsU32(#[source] TryFromIntError),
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
    KvPageTableIndexExceedsUsize(#[source] TryFromIntError),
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
    #[error(
        "the recurrent state fragment address rows of the sequence slots have a byte range past usize"
    )]
    RecurrentStateFragmentAddressRowOverflow,
    #[error(
        "the recurrent state fragment address row of a sequence slot cannot be carved out of the workspace"
    )]
    RecurrentStateFragmentAddressRowNotCarved(#[source] CudaDeviceRegionError),
    #[error(
        "the recurrent state page {recurrent_state_page} of sequence slot {sequence_slot} is outside the {kv_page_count} KV pages"
    )]
    RecurrentStatePageOutsideCache {
        sequence_slot: u32,
        recurrent_state_page: u32,
        kv_page_count: u32,
    },
    #[error("a sequence slot does not fit usize")]
    SequenceSlotExceedsUsize(#[source] TryFromIntError),
    #[error(
        "a sequence slot's KV page table region cannot be carved from the resident KV page tables"
    )]
    KvPageTableRegionNotCarved(#[source] CudaDeviceRegionError),
    #[error(
        "the new token offset {new_token_offset} is outside the {new_token_count} new tokens of sequence slot {sequence_slot}"
    )]
    NewTokenOffsetOutsideNewTokens {
        sequence_slot: u32,
        new_token_offset: u32,
        new_token_count: u32,
    },
    #[error("the {new_token_count} new tokens of sequence slot {sequence_slot} do not fit 32 bits")]
    NewTokenCountExceedsU32 {
        sequence_slot: u32,
        new_token_count: usize,
    },
    #[error("the round {round_index} of a step holds no tokens")]
    RoundWithoutTokens { round_index: usize },
    #[error(
        "sequence slot {sequence_slot} has a segment ending at new token offset {segment_end}, not after its first new token offset {first_new_token_offset}"
    )]
    SequenceSegmentWithoutTokens {
        sequence_slot: u32,
        first_new_token_offset: u32,
        segment_end: u32,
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
        "a snapshot of sequence slot {sequence_slot} holds {snapshot_kv_page_count} pages, but one recurrent state occupies {kv_pages_per_recurrent_state}"
    )]
    SnapshotPageCountDiffersFromRecurrentState {
        sequence_slot: u32,
        snapshot_kv_page_count: usize,
        kv_pages_per_recurrent_state: usize,
    },
    #[error(
        "the snapshot KV page {snapshot_kv_page} of sequence slot {sequence_slot} is outside the {kv_page_count} KV pages"
    )]
    SnapshotKvPageOutsideCache {
        sequence_slot: u32,
        snapshot_kv_page: u32,
        kv_page_count: u32,
    },
    #[error(
        "the sequence slot {sequence_slot} is outside the {sequence_slot_count} sequence slots"
    )]
    SequenceSlotOutsideBackend {
        sequence_slot: u32,
        sequence_slot_count: usize,
    },
    #[error("the sequence slot {sequence_slot} is scheduled twice in one step")]
    SequenceSlotScheduledTwice { sequence_slot: u32 },
    #[error("the step's {sequence_count} sequences exceed the {batch_row_capacity} batch rows")]
    StepSequencesPastBatchRows {
        sequence_count: usize,
        batch_row_capacity: NonZeroUsize,
    },
    #[error(
        "{value_byte_count} bytes of {region:?} exceed its region of {region_byte_count} bytes"
    )]
    StepMetadataPastItsRegion {
        region: StepMetadataRegion,
        value_byte_count: usize,
        region_byte_count: usize,
    },
    #[error(
        "the {encoded_byte_count}-byte encoded prefix of step metadata exceeds its span of {span_byte_count} bytes"
    )]
    EncodedPrefixPastSpan {
        encoded_byte_count: usize,
        span_byte_count: usize,
    },
    #[error(
        "{value_byte_count} bytes of {region:?} at offset {byte_offset_in_span} go past the metadata span of {span_byte_count} bytes"
    )]
    StepMetadataRegionPastItsSpan {
        region: StepMetadataRegion,
        byte_offset_in_span: usize,
        value_byte_count: usize,
        span_byte_count: usize,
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
}
