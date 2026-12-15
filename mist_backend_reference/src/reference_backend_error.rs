use std::num::TryFromIntError;

use thiserror::Error;

use mist_decoder_layout_fixtures::decoder_layout_fixtures_error::DecoderLayoutFixturesError;
use mist_f64_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;

#[derive(Debug, Error)]
pub enum ReferenceBackendError {
    #[error("the highest vocabulary logit of a row cannot be found")]
    HighestVocabularyLogitNotFound(#[source] FiniteLogitsError),
    #[error("selected logit token id {token_id} exceeds vocabulary size {vocabulary_size}")]
    SelectedLogitTokenOutOfVocabulary {
        token_id: u32,
        vocabulary_size: usize,
    },
    #[error("the model's embedding rows cannot be numbered with 32-bit token ids")]
    EmbeddingRowCountExceedsU32(#[source] TryFromIntError),
    #[error("the token at offset {page_offset} of the KV page {kv_page} was never written")]
    KvCellNotWritten { kv_page: u32, page_offset: u64 },
    #[error("the KV page {kv_page} holds a recurrent state snapshot, not KV cells")]
    KvPageHoldsRecurrentState { kv_page: u32 },
    #[error("sequence slot {sequence_slot} has no pages assigned to keep resident")]
    SequencePagesNotResident { sequence_slot: u32 },
    #[error("the {kv_page_count} pages of the KV page table do not reach position {position}")]
    KvPageTableTooShort { position: u64, kv_page_count: usize },
    #[error("a token position does not fit in memory")]
    PositionExceedsUsize(#[source] TryFromIntError),
    #[error("the reference transformer cannot compute the step")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
    #[error(
        "the recurrent state page {recurrent_state_page} of sequence slot {sequence_slot} does not summarize its KV prefix"
    )]
    ResidentStateDoesNotMatchKvPrefix {
        sequence_slot: u32,
        recurrent_state_page: u32,
    },
    #[error(
        "the recurrent state page {recurrent_state_page} of sequence slot {sequence_slot} holds KV cells"
    )]
    RecurrentStatePageHoldsKvCells {
        sequence_slot: u32,
        recurrent_state_page: u32,
    },
    #[error(
        "the recurrent state page {recurrent_state_page} of sequence slot {sequence_slot} was never written"
    )]
    RecurrentStatePageNeverWritten {
        sequence_slot: u32,
        recurrent_state_page: u32,
    },
    #[error(
        "sequence slot {sequence_slot} is assigned {assigned_page_count} recurrent state pages, but the backend profile holds a recurrent state in {profile_page_count}"
    )]
    RecurrentStatePageCountDiffersFromProfile {
        sequence_slot: u32,
        assigned_page_count: usize,
        profile_page_count: u64,
    },
    #[error(
        "the backend profile holds a recurrent state in {profile_page_count} pages, but the model carries no recurrent state"
    )]
    RecurrentStatePagesForStatelessModel { profile_page_count: u64 },
    #[error(
        "the backend profile holds no recurrent state pages, but the model carries recurrent state"
    )]
    NoRecurrentStatePagesForStatefulModel,
    #[error(
        "sequence slot {sequence_slot} resumes a model with recurrent state from a snapshot without state pages"
    )]
    SnapshotHoldingNoPages { sequence_slot: u32 },
    #[error(
        "a snapshot after {token_count} tokens lies outside the {new_token_count} new tokens starting at position {first_new_token_position}"
    )]
    SnapshotTokenCountOutsideStep {
        token_count: u32,
        first_new_token_position: u32,
        new_token_count: usize,
    },
    #[error("the backend profile's batch rows cannot be numbered with 32-bit sequence slots")]
    BatchRowCapacityExceedsU32(#[source] TryFromIntError),
    #[error("the sequence slot {sequence_slot} is outside the backend profile")]
    SequenceSlotOutsideProfile { sequence_slot: u32 },
    #[error("the snapshot in state page {snapshot_kv_page} does not summarize the KV prefix")]
    SnapshotKvPageDoesNotMatchKvPrefix { snapshot_kv_page: u32 },
    #[error("the state page {snapshot_kv_page} holds KV cells, not a recurrent state snapshot")]
    SnapshotKvPageHoldsKvCells { snapshot_kv_page: u32 },
    #[error("no recurrent state snapshot was saved in the state page {snapshot_kv_page}")]
    SnapshotKvPageNotSaved { snapshot_kv_page: u32 },
    #[error("synthetic decoder layout failed to derive")]
    DecoderLayoutFixtures(#[source] DecoderLayoutFixturesError),
    #[error("synthetic safetensors shard failed to write")]
    WrittenShard(#[source] WrittenShardError),
    #[error("synthetic safetensors shard failed to generate")]
    SyntheticSafetensorsShard(#[source] SyntheticSafetensorsShardError),
    #[error(
        "sequence slot {sequence_slot} starts from a zeroed recurrent state after a KV prefix of {kv_prefix_token_count} tokens"
    )]
    ZeroedStateWithNonEmptyKvPrefix {
        sequence_slot: u32,
        kv_prefix_token_count: usize,
    },
}
