use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepCapacity {
    pub token_budget: NonZeroU32,
    pub batch_row_capacity: NonZeroU32,
    pub max_kv_pages_per_sequence: NonZeroU32,
    pub kv_page_table_entry_count: NonZeroU32,
    pub attention_key_split_record_capacity: NonZeroU32,
    pub mid_segment_snapshot_capacity: NonZeroU32,
}
