use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MidSegmentSnapshotSave<'step> {
    pub snapshot_token_count_in_segment: u32,
    pub snapshot_save: &'step RecurrentStateSnapshotSave,
}
