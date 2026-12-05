#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshot {
    Absent,
    Saved { snapshot_kv_pages: Vec<u32> },
}

impl StateSnapshot {
    pub const fn page_count(&self) -> u64 {
        self.snapshot_kv_pages().len() as u64
    }

    pub const fn snapshot_kv_pages(&self) -> &[u32] {
        match self {
            Self::Absent => &[],
            Self::Saved { snapshot_kv_pages } => snapshot_kv_pages.as_slice(),
        }
    }
}
