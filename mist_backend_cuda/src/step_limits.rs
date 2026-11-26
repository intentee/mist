use std::num::NonZeroU32;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepLimits {
    pub token_budget: usize,
    pub batch_row_capacity: NonZeroUsize,
    pub page_table_entry_capacity: usize,
    pub state_slot_count: NonZeroU32,
    pub kv_page_count: u32,
    pub key_value_slot_count: NonZeroU32,
    pub tokens_per_kv_page: NonZeroU32,
    pub embedding_row_count: u32,
}
