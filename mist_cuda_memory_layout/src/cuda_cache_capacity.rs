use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaCacheCapacity {
    pub kv_page_count: u32,
    pub state_slot_count: u32,
    pub tokens_per_kv_page: NonZeroU32,
}
