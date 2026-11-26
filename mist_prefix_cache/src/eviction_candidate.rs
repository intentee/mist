use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EvictionCandidate {
    pub last_use: u64,
    pub node_id: PrefixNodeId,
}
