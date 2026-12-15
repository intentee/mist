use mist_chat_prompt::thinking_mode::ThinkingMode;

use crate::required_sampling_parameters::RequiredSamplingParameters;

/// Locked sampling parameters enforced by `/v1/chat/completions` per thinking mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequiredChatSampling {
    thinking: RequiredSamplingParameters,
    non_thinking: RequiredSamplingParameters,
}

impl RequiredChatSampling {
    /// Official Qwen4-35B-A3B sampling parameters (`1.0 / 0.95 / 20` thinking; `0.7 / 0.80 / 20` non-thinking).
    #[must_use]
    pub const fn qwen4_official() -> Self {
        Self {
            thinking: RequiredSamplingParameters::qwen4_thinking(),
            non_thinking: RequiredSamplingParameters::qwen4_non_thinking(),
        }
    }

    /// Returns the concise mode label for error reporting (`"thinking"` or `"non-thinking"`).
    #[must_use]
    pub const fn mode_label(thinking_mode: ThinkingMode) -> &'static str {
        match thinking_mode {
            ThinkingMode::Disabled => "non-thinking",
            ThinkingMode::Enabled(_) => "thinking",
        }
    }

    /// Returns the required sampling parameters for `thinking_mode`.
    #[must_use]
    pub const fn parameters_for_mode(
        &self,
        thinking_mode: ThinkingMode,
    ) -> RequiredSamplingParameters {
        match thinking_mode {
            ThinkingMode::Disabled => self.non_thinking,
            ThinkingMode::Enabled(_) => self.thinking,
        }
    }
}
