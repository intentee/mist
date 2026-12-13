use crate::planned_state_snapshot::PlannedStateSnapshot;

pub struct SequenceStepCommit {
    pub sequence_slot: u32,
    pub next_cached_token_count: usize,
    pub next_token_position: u32,
    pub planned_state_snapshots: Vec<PlannedStateSnapshot>,
    pub draft_token_ids: Vec<u32>,
}
