use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::sequence_readout::SequenceReadout;

use crate::step_token_span::StepTokenSpan;

pub struct AdmittedSequenceMemoryStep {
    pub token_span: StepTokenSpan,
    pub prompt_last_full_page_tokens: usize,
    pub readout: SequenceReadout,
    pub fork_snapshot_saves: Vec<RecurrentStateSnapshotSave>,
}
