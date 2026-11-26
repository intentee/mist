use serde::Deserialize;

use crate::openai_tool_call::OpenAiToolCall;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiChatMessage {
    Assistant {
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<OpenAiToolCall>>,
    },
    System {
        content: String,
    },
    Tool {
        content: String,
        tool_call_id: String,
    },
    User {
        content: String,
    },
}
