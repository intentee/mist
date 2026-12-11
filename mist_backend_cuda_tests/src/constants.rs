/// The KV cell pages the tiny backends' pool holds before its recurrent-state pages.
pub const TINY_KV_CELL_PAGE_COUNT: u32 = 8;

/// The sequence slots of the tiny backends.
pub const TINY_SEQUENCE_SLOT_COUNT: u32 = 3;

/// The served context of the tiny backends: two pages of 64 tokens each.
pub const TINY_MAX_CONTEXT_TOKENS: u64 = 128;
