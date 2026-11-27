use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SnapshotSaveAtOffset<'step> {
    pub new_token_offset: u32,
    pub save: &'step RecurrentStateSnapshotSave,
}
