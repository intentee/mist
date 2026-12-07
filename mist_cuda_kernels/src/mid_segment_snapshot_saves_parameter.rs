#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MidSegmentSnapshotSavesParameter {
    pub sequence_snapshot_starts: u64,
    pub sequence_snapshot_counts: u64,
    pub snapshot_token_counts_in_segment: u64,
    pub fragments: u64,
    pub snapshot_capacity: u32,
}
