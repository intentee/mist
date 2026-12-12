use std::mem;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StateSnapshot {
    Absent,
    Saved { snapshot_pages: Vec<u32> },
}

impl StateSnapshot {
    pub const fn is_saved(&self) -> bool {
        matches!(self, Self::Saved { .. })
    }

    pub const fn page_count(&self) -> u64 {
        self.snapshot_pages().len() as u64
    }

    pub const fn snapshot_pages(&self) -> &[u32] {
        match self {
            Self::Absent => &[],
            Self::Saved { snapshot_pages } => snapshot_pages.as_slice(),
        }
    }

    pub fn take_snapshot_pages(&mut self) -> Vec<u32> {
        match mem::replace(self, Self::Absent) {
            Self::Absent => Vec::new(),
            Self::Saved { snapshot_pages } => snapshot_pages,
        }
    }
}
