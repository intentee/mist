use std::num::NonZeroU32;

/// The tokens one KV page holds: 64, the page of the hybrid cache, which pages attention KV and keeps each sequence's recurrent state in fixed slots.
pub const TOKENS_PER_KV_PAGE: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);

/// The most batch rows one step holds: vLLM 0.34.0's default `max_num_seqs` for `vllm serve` on a GPU under 70 GiB (`vllm/engine/arg_utils.py:3042`), so mist and vLLM are compared at their default settings.
pub const MAX_BATCH_ROWS: NonZeroU32 = NonZeroU32::MIN.saturating_add(255);

/// The tokens one step schedules: vLLM 0.34.0's default `max_num_batched_tokens` for `vllm serve` on a GPU under 70 GiB (`vllm/engine/arg_utils.py:3034-3043`), so mist and vLLM are compared at their default settings.
pub const STEP_TOKEN_BUDGET: NonZeroU32 = NonZeroU32::MIN.saturating_add(2047);
