use serde::Deserialize;

use mist_chat_prompt::reasoning_effort::ReasoningEffort;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiReasoningEffort {
    Low,
    Medium,
    Xhigh,
}

impl From<OpenAiReasoningEffort> for ReasoningEffort {
    fn from(openai_reasoning_effort: OpenAiReasoningEffort) -> Self {
        match openai_reasoning_effort {
            OpenAiReasoningEffort::Low => Self::Low,
            OpenAiReasoningEffort::Medium => Self::Medium,
            OpenAiReasoningEffort::Xhigh => Self::Xhigh,
        }
    }
}
