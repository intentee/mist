use std::num::NonZeroU32;

pub const TOKENS_PER_KV_PAGE: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);

pub const MAX_BATCH_ROWS: NonZeroU32 = NonZeroU32::MIN.saturating_add(255);

/// The tokens one step schedules: vLLM's default token budget, verified with its source in TODO.md ("step budget and batch rows from vLLM's defaults").
pub const STEP_TOKEN_BUDGET: NonZeroU32 = NonZeroU32::MIN.saturating_add(2047);
