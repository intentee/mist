use serde::Deserialize;

use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;

/// `OpenAI` `reasoning_effort` values backed by Qwen4's trained effort states (`off`, `low`, `high`, `xhigh`).
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiReasoningEffort {
    High,
    Low,
    None,
    Xhigh,
}

impl OpenAiReasoningEffort {
    /// Converts an `OpenAI` reasoning effort into Qwen4's corresponding [`ThinkingMode`].
    #[must_use]
    pub const fn into_thinking_mode(self) -> ThinkingMode {
        match self {
            Self::None => ThinkingMode::Disabled,
            Self::Low => {
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low))
            }
            Self::High => {
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::High))
            }
            Self::Xhigh => {
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use mist_chat_prompt::reasoning_effort::ReasoningEffort;
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;

    use super::OpenAiReasoningEffort;

    #[test]
    fn trained_openai_reasoning_effort_names_map_and_untrained_names_are_rejected() {
        assert_eq!(
            ["none", "low", "high", "xhigh", "medium", "minimal", "max"].map(|name| {
                serde_json::from_value::<OpenAiReasoningEffort>(Value::from(name))
                    .map(OpenAiReasoningEffort::into_thinking_mode)
                    .ok()
            }),
            [
                Some(ThinkingMode::Disabled),
                Some(ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Low,
                ))),
                Some(ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::High,
                ))),
                Some(ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Xhigh,
                ))),
                None,
                None,
                None,
            ]
        );
    }
}
