use std::num::TryFromIntError;

use thiserror::Error;

use mist_readout_program_reference::reference_readout_program_error::ReferenceReadoutProgramError;
use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;

#[derive(Debug, Error)]
pub enum ReferenceBackendError {
    #[error("the highest vocabulary logit of a row cannot be found")]
    HighestVocabularyLogitNotFound(#[source] FiniteLogitsError),
    #[error("the model's embedding rows cannot be numbered with 32-bit token ids")]
    EmbeddingRowCountExceedsU32(#[source] TryFromIntError),
    #[error("the token at offset {page_offset} of the KV page {kv_page} was never written")]
    KvCellNotWritten { kv_page: u32, page_offset: u64 },
    #[error("the KV page {kv_page} holds a recurrent state snapshot, not KV cells")]
    KvPageHoldsRecurrentState { kv_page: u32 },
    #[error("state slot {state_slot} has no KV page table assigned to keep resident")]
    KvPageTableNotResident { state_slot: u32 },
    #[error("the {kv_page_count} pages of the KV page table do not reach position {position}")]
    KvPageTableTooShort { position: u64, kv_page_count: usize },
    #[error(
        "the hidden state of new token {new_token_offset} was requested, but the step holds {new_token_count} new tokens"
    )]
    NewTokenOffsetOutsideNewTokens {
        new_token_offset: u32,
        new_token_count: usize,
    },
    #[error("a token position does not fit in memory")]
    PositionExceedsUsize(#[source] TryFromIntError),
    #[error("the readout program cannot be executed on a final hidden state")]
    ReadoutProgramNotExecuted(#[source] ReferenceReadoutProgramError),
    #[error("the reference transformer cannot compute the step")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
    #[error(
        "the resident recurrent state of state slot {state_slot} does not summarize its KV prefix"
    )]
    ResidentStateDoesNotMatchKvPrefix { state_slot: u32 },
    #[error(
        "state slot {state_slot} resumes a model with recurrent state from a snapshot without state pages"
    )]
    SnapshotHoldingNoPages { state_slot: u32 },
    #[error(
        "a snapshot after {token_count} tokens lies outside the {new_token_count} new tokens starting at position {first_new_token_position}"
    )]
    SnapshotTokenCountOutsideStep {
        token_count: u32,
        first_new_token_position: u32,
        new_token_count: usize,
    },
    #[error("the backend profile's state slots cannot be numbered with 32-bit ids")]
    StateSlotCountExceedsU32(#[source] TryFromIntError),
    #[error("the state slot {state_slot} is outside the backend profile")]
    StateSlotOutsideProfile { state_slot: u32 },
    #[error("the snapshot in state page {snapshot_kv_page} does not summarize the KV prefix")]
    SnapshotKvPageDoesNotMatchKvPrefix { snapshot_kv_page: u32 },
    #[error("the state page {snapshot_kv_page} holds KV cells, not a recurrent state snapshot")]
    SnapshotKvPageHoldsKvCells { snapshot_kv_page: u32 },
    #[error("no recurrent state snapshot was saved in the state page {snapshot_kv_page}")]
    SnapshotKvPageNotSaved { snapshot_kv_page: u32 },
    #[error(
        "state slot {state_slot} starts from a zeroed recurrent state after a KV prefix of {kv_prefix_token_count} tokens"
    )]
    ZeroedStateWithNonEmptyKvPrefix {
        state_slot: u32,
        kv_prefix_token_count: usize,
    },
}
