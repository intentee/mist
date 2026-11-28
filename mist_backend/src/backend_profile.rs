use std::num::NonZeroU64;

use crate::backend_memory_footprint::BackendMemoryFootprint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendProfile {
    pub tokens_per_kv_page: NonZeroU64,
    pub max_kv_pages_per_sequence: u64,
    pub step_token_budget: NonZeroU64,
    pub batch_row_capacity: u64,
    pub kv_pages_per_recurrent_state: u64,
    pub memory_footprint: BackendMemoryFootprint,
}
