#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshotAttachment {
    Attached,
    NotNeeded { unused_snapshot_kv_pages: Vec<u32> },
}
