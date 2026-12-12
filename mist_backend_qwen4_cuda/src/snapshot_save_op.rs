/// Device-side recurrent state snapshot save operation to enqueue after a sub-round.
#[derive(Clone, Copy, Debug)]
pub struct SnapshotSaveOp {
    pub source_slot: u32,
    pub snapshot_slot: u32,
}
