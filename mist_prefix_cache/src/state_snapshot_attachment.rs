#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshotAttachment {
    Attached,
    NotNeeded { unused_state_pages: Vec<u32> },
}
