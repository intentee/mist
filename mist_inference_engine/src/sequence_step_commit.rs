use crate::planned_state_snapshot::PlannedStateSnapshot;

pub struct SequenceStepCommit {
    pub next_token_position: u32,
    pub planned_state_snapshots: Vec<PlannedStateSnapshot>,
}
