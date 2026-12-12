use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvPageInsertion {
    Inserted {
        node_id: PrefixNodeId,
    },
    AlreadyCached {
        node_id: PrefixNodeId,
        cached_kv_page: u32,
    },
}
