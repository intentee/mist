use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepLimits {
    pub token_budget: u32,
    pub batch_row_capacity: u32,
    pub page_table_entry_capacity: u32,
    pub state_slot_count: NonZeroU32,
    pub kv_page_count: u32,
    pub key_value_slot_count: NonZeroU32,
    pub tokens_per_kv_page: NonZeroU32,
    pub embedding_row_count: u32,
}
