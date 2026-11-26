#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvPageDemand {
    kv_pages: u64,
}

impl KvPageDemand {
    #[must_use]
    pub const fn without_shared_kv_pages(self, shared_kv_page_count: u64) -> Self {
        Self {
            kv_pages: self.kv_pages.saturating_sub(shared_kv_page_count),
        }
    }

    pub(crate) const fn new(kv_pages: u64) -> Self {
        Self { kv_pages }
    }

    #[must_use]
    pub const fn kv_pages(self) -> u64 {
        self.kv_pages
    }
}
