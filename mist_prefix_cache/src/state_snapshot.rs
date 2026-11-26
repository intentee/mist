#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshot {
    Absent,
    Saved { state_pages: Vec<u32> },
}

impl StateSnapshot {
    pub const fn page_count(&self) -> u64 {
        match self {
            Self::Absent => 0,
            Self::Saved { state_pages } => state_pages.len() as u64,
        }
    }
}
