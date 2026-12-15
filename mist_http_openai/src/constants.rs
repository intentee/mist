use std::num::NonZeroUsize;

/// Maximum stop sequences accepted by the `OpenAI` completions and chat endpoints.
pub const MAX_STOP_SEQUENCE_COUNT: usize = 4;
/// Bounded SSE event channel capacity per streaming request.
pub const SSE_EVENT_CHANNEL_CAPACITY: usize = 64;
/// Default max generated tokens for `/v1/completions` and non-thinking `/v1/chat/completions`.
pub const DEFAULT_MAX_COMPLETION_TOKENS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(4_095);
/// Default max generated tokens for thinking `/v1/chat/completions` (Qwen4 official budget).
pub const DEFAULT_THINKING_MAX_COMPLETION_TOKENS: NonZeroUsize =
    NonZeroUsize::MIN.saturating_add(32_767);

/// Decimal tolerance when matching client sampling floats against required presets (`f32`-safe).
pub const SAMPLING_PARAMETER_FLOAT_TOLERANCE: f64 = 1e-6;

/// Official Qwen4-35B-A3B thinking sampling temperature.
pub const QWEN4_THINKING_TEMPERATURE: f64 = 1.0;
/// Official Qwen4-35B-A3B thinking sampling top-p.
pub const QWEN4_THINKING_TOP_P: f64 = 0.95;
/// Official Qwen4-35B-A3B thinking sampling top-k.
pub const QWEN4_THINKING_TOP_K: u32 = 20;

/// Official Qwen4-35B-A3B non-thinking sampling temperature.
pub const QWEN4_NON_THINKING_TEMPERATURE: f64 = 0.7;
/// Official Qwen4-35B-A3B non-thinking sampling top-p.
pub const QWEN4_NON_THINKING_TOP_P: f64 = 0.80;
/// Official Qwen4-35B-A3B non-thinking sampling top-k.
pub const QWEN4_NON_THINKING_TOP_K: u32 = 20;
