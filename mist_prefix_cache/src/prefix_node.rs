use crate::prefix_node_id::PrefixNodeId;
use crate::prefix_node_key::PrefixNodeKey;
use crate::state_snapshot::StateSnapshot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixNode {
    pub node_id: PrefixNodeId,
    pub key: PrefixNodeKey,
    pub kv_page: u32,
    pub state_snapshot: StateSnapshot,
    pub retain_count: usize,
    pub child_count: usize,
    pub last_use_tick: u64,
}

impl PrefixNode {
    pub const fn checked_owned_page_count(&self) -> Option<u64> {
        self.state_snapshot.page_count().checked_add(1)
    }

    pub const fn is_eviction_candidate(&self) -> bool {
        self.retain_count == 0 && self.child_count == 0
    }
}
