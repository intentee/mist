use std::num::NonZeroU32;

/// The most batch rows one step holds: vLLM 0.34.0's default `max_num_seqs` for `vllm serve` on a GPU under 70 GiB (`vllm/engine/arg_utils.py:3042`), recorded in TODO.md ("Default serving limits").
pub const MAX_BATCH_ROWS: NonZeroU32 = NonZeroU32::MIN.saturating_add(255);

/// The tokens one step schedules: vLLM's default token budget, verified with its source in TODO.md ("step budget and batch rows from vLLM's defaults").
pub const STEP_TOKEN_BUDGET: NonZeroU32 = NonZeroU32::MIN.saturating_add(2047);
