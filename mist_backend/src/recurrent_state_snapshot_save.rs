#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentStateSnapshotSave {
    pub token_count: u32,
    pub snapshot_kv_pages: Vec<u32>,
}
