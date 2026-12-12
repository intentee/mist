use serde::Deserialize;

use mist_chat_prompt::reasoning_effort::ReasoningEffort;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiReasoningEffort {
    High,
    Low,
    Medium,
    Xhigh,
}

impl From<OpenAiReasoningEffort> for ReasoningEffort {
    fn from(openai_reasoning_effort: OpenAiReasoningEffort) -> Self {
        match openai_reasoning_effort {
            OpenAiReasoningEffort::High => Self::High,
            OpenAiReasoningEffort::Low => Self::Low,
            OpenAiReasoningEffort::Medium => Self::Medium,
            OpenAiReasoningEffort::Xhigh => Self::Xhigh,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use mist_chat_prompt::reasoning_effort::ReasoningEffort;

    use super::OpenAiReasoningEffort;

    #[test]
    fn each_openai_reasoning_effort_name_selects_its_reasoning_effort() {
        assert_eq!(
            ["low", "medium", "high", "xhigh"].map(|name| {
                serde_json::from_value::<OpenAiReasoningEffort>(Value::from(name))
                    .map(ReasoningEffort::from)
                    .ok()
            }),
            [
                Some(ReasoningEffort::Low),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::High),
                Some(ReasoningEffort::Xhigh)
            ]
        );
    }
}
