/// Pages reclaimed from the prefix cache, split by KV-page and snapshot pools.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReclaimedCachePages {
    pub kv_pages: Vec<u32>,
    pub snapshot_pages: Vec<u32>,
}
