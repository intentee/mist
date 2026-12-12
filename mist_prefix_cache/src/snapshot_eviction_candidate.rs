use crate::prefix_node_id::PrefixNodeId;
use crate::snapshot_eviction_priority::SnapshotEvictionPriority;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SnapshotEvictionCandidate {
    pub priority: SnapshotEvictionPriority,
    pub last_use_tick: u64,
    pub node_id: PrefixNodeId,
}
