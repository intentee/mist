#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RecurrentStateSource {
    Zeroed,
    Resident,
    Snapshot { state_pages: Vec<u32> },
}
