use crate::snapshot_eviction_candidate::SnapshotEvictionCandidate;

pub struct PrefixNodeAfterRelease {
    pub retain_count_is_zero: bool,
    pub is_eviction_candidate: bool,
    pub snapshot_page_count: u64,
    pub previous_snapshot_candidate: Option<SnapshotEvictionCandidate>,
    pub updated_snapshot_candidate: Option<SnapshotEvictionCandidate>,
}
