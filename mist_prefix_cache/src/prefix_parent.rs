use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PrefixParent {
    Root,
    Node { node_id: PrefixNodeId },
}
