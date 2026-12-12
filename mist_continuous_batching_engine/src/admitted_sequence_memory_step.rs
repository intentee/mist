use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::step_token_span::StepTokenSpan;

pub struct AdmittedSequenceMemoryStep {
    pub token_span: StepTokenSpan,
    pub prompt_last_full_page_tokens: usize,
    pub fork_snapshot_saves: Vec<RecurrentStateSnapshotSave>,
}
