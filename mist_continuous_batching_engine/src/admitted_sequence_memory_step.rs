use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::planned_state_snapshot::PlannedStateSnapshot;
use crate::step_token_span::StepTokenSpan;

pub struct AdmittedSequenceMemoryStep<'step> {
    pub token_span: StepTokenSpan,
    pub prompt_last_full_page_tokens: usize,
    pub explicit_snapshot_prefix_token_counts: &'step [usize],
    pub fork_snapshot_saves: Vec<RecurrentStateSnapshotSave>,
    pub in_progress_snapshots: &'step mut Vec<PlannedStateSnapshot>,
}
