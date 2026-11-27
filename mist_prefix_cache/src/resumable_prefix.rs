use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResumablePrefix {
    pub token_count: usize,
    pub node_path: Vec<PrefixNodeId>,
    pub kv_page_table: Vec<u32>,
    pub resume_snapshot_kv_pages: Vec<u32>,
}
