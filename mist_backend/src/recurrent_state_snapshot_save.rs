#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentStateSnapshotSave {
    pub token_count: u32,
    pub state_pages: Vec<u32>,
}
