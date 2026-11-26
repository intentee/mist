use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendProfile {
    pub tokens_per_kv_page: NonZeroU64,
    pub step_token_budget: NonZeroU64,
    pub workspace_bytes: u64,
    pub graph_pool_bytes: u64,
    pub state_slot_count: u64,
}
