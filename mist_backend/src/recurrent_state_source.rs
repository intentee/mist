#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RecurrentStateSource {
    Zeroed,
    Resident,
    Snapshot { snapshot_kv_pages: Vec<u32> },
}
