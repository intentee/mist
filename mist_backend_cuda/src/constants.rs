use std::num::NonZeroU32;

pub const TOKENS_PER_KV_PAGE: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);

pub const MAX_BATCH_ROWS: NonZeroU32 = NonZeroU32::MIN.saturating_add(255);
