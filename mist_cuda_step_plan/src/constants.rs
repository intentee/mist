use std::num::NonZeroU32;

/// The tokens one KV page holds: the plan's page size, chosen in TODO.md ("Hybrid memory: 64-token pages plus fixed state slots") and kept when the CUDA profile was grounded ("64-token KV pages (the plan's page size)").
pub const TOKENS_PER_KV_PAGE: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);
