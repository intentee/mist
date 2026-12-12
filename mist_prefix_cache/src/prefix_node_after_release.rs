use crate::snapshot_eviction_candidate::SnapshotEvictionCandidate;

pub struct PrefixNodeAfterRelease {
    pub retain_count_is_zero: bool,
    pub childless: bool,
    pub snapshot_page_count: u64,
    pub snapshot_candidate: Option<SnapshotEvictionCandidate>,
}
