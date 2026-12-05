use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EvictionCandidate {
    pub last_use_tick: u64,
    pub node_id: PrefixNodeId,
}
