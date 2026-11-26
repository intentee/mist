use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendMemoryFootprint {
    pub weights_and_workspace_bytes: u64,
    pub graph_pool_bytes: u64,
    pub bytes_per_kv_page: NonZeroU64,
    pub bytes_per_state_slot: u64,
}
