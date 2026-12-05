#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvPageDemand {
    kv_cache: u64,
    recurrent_state: u64,
    private_snapshots: u64,
}

impl KvPageDemand {
    #[must_use]
    pub const fn without_shared_kv_pages(self, shared_kv_page_count: u64) -> Self {
        Self {
            kv_cache: self.kv_cache.saturating_sub(shared_kv_page_count),
            recurrent_state: self.recurrent_state,
            private_snapshots: self.private_snapshots,
        }
    }

    pub(crate) const fn new(kv_cache: u64, recurrent_state: u64, private_snapshots: u64) -> Self {
        Self {
            kv_cache,
            recurrent_state,
            private_snapshots,
        }
    }

    #[must_use]
    pub const fn page_count(self) -> u64 {
        self.kv_cache
            .saturating_add(self.recurrent_state)
            .saturating_add(self.private_snapshots)
    }

    pub(crate) const fn kv_cache_page_count(self) -> u64 {
        self.kv_cache
    }

    pub(crate) const fn private_snapshot_kv_page_count(self) -> u64 {
        self.private_snapshots
    }

    pub(crate) const fn recurrent_state_page_count(self) -> u64 {
        self.recurrent_state
    }
}
