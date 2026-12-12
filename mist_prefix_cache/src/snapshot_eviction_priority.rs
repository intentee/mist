/// Eviction order for cached recurrent-state snapshots: superseded interior snapshots before tip snapshots.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SnapshotEvictionPriority {
    Superseded,
    Tip,
}
