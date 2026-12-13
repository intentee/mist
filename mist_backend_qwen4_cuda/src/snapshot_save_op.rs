/// Recurrent state snapshot save operation to enqueue between unified pages after a sub-round.
#[derive(Clone, Debug)]
pub struct SnapshotSaveOp {
    pub source_slot: u32,
    pub source_pages: Vec<u32>,
    pub snapshot_pages: Vec<u32>,
}
