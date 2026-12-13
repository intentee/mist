use std::num::NonZeroU32;

use crate::snapshot_save_op::SnapshotSaveOp;

#[derive(Debug)]
pub struct PendingDeferredVerifyState {
    pub token_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub sequence_slots: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_past_lengths: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub pre_round_prev_two_tokens: Vec<[u32; 2]>,
    pub snapshot_saves: Vec<SnapshotSaveOp>,
}
