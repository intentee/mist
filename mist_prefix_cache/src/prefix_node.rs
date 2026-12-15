use crate::prefix_node_id::PrefixNodeId;
use crate::prefix_node_key::PrefixNodeKey;
use crate::snapshot_eviction_candidate::SnapshotEvictionCandidate;
use crate::snapshot_eviction_priority::SnapshotEvictionPriority;
use crate::state_snapshot::StateSnapshot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixNode {
    pub node_id: PrefixNodeId,
    pub key: PrefixNodeKey,
    pub kv_page: u32,
    pub state_snapshot: StateSnapshot,
    pub snapshot_superseded: bool,
    pub protect_snapshot_from_superseding: bool,
    pub retain_count: usize,
    pub snapshot_retain_count: usize,
    pub child_count: usize,
    pub last_use_tick: u64,
}

impl PrefixNode {
    pub const fn is_eviction_candidate(&self) -> bool {
        self.retain_count == 0 && self.snapshot_retain_count == 0 && self.child_count == 0
    }

    pub const fn snapshot_eviction_candidate(&self) -> Option<SnapshotEvictionCandidate> {
        if self.state_snapshot.is_saved()
            && self.snapshot_retain_count == 0
            && (self.retain_count == 0 || self.snapshot_superseded)
        {
            Some(SnapshotEvictionCandidate {
                priority: if self.snapshot_superseded {
                    SnapshotEvictionPriority::Superseded
                } else {
                    SnapshotEvictionPriority::Tip
                },
                last_use_tick: self.last_use_tick,
                node_id: self.node_id,
            })
        } else {
            None
        }
    }
}
