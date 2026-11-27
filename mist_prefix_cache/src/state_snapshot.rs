#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshot {
    Absent,
    Saved { snapshot_kv_pages: Vec<u32> },
}

impl StateSnapshot {
    pub const fn page_count(&self) -> u64 {
        match self {
            Self::Absent => 0,
            Self::Saved { snapshot_kv_pages } => snapshot_kv_pages.len() as u64,
        }
    }
}
