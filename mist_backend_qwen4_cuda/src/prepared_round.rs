use std::num::NonZeroU32;

use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

use crate::readout_destination::ReadoutDestination;
use crate::round_readout_kind::RoundReadoutKind;
use crate::slot_preparation::SlotPreparation;
use crate::snapshot_save_op::SnapshotSaveOp;

/// One executable sub-round of a [`mist_backend::backend_step::BackendStep`] ready for async H2D metadata upload and GPU launch.
#[derive(Debug)]
pub struct PreparedRound {
    pub preparations: Vec<SlotPreparation>,
    pub snapshot_saves: Vec<SnapshotSaveOp>,
    pub token_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub conv_chunk_count: NonZeroU32,
    pub delta_rule_chunk_count: NonZeroU32,
    pub token_ids: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub page_tables: Vec<u32>,
    pub sequence_slots: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_past_lengths: Vec<u32>,
    pub sequence_page_table_offsets: Vec<u32>,
    pub conv_token_chunks: Vec<u32>,
    pub delta_rule_chunks: Vec<u32>,
    pub ple_row_ids: Vec<[u64; PLE_NGRAM_HEAD_COUNT]>,
    pub readout_row_indices: Vec<u32>,
    pub readout_destinations: Vec<ReadoutDestination>,
    pub readout_kind: RoundReadoutKind,
}
