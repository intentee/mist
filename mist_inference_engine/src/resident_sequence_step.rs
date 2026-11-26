use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::sequence_readout::SequenceReadout;

pub struct ResidentSequenceStep {
    pub token_count: usize,
    pub cacheable_token_count: usize,
    pub readout: SequenceReadout,
    pub fork_snapshot_saves: Vec<RecurrentStateSnapshotSave>,
}
