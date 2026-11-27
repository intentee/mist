use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaCacheCapacity {
    pub kv_pages: NonZeroU32,
    pub state_slots: NonZeroU32,
}
