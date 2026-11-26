use serde::Deserialize;

use mist_chat_prompt::thinking_mode::ThinkingMode;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiThinking {
    Disabled,
    Enabled,
}

impl From<OpenAiThinking> for ThinkingMode {
    fn from(openai_thinking: OpenAiThinking) -> Self {
        match openai_thinking {
            OpenAiThinking::Disabled => Self::Disabled,
            OpenAiThinking::Enabled => Self::Enabled,
        }
    }
}
