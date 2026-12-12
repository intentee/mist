use serde::Deserialize;

use crate::openai_message_content::OpenAiMessageContent;
use crate::openai_tool_call::OpenAiToolCall;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiChatMessage {
    Assistant {
        content: Option<OpenAiMessageContent>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<OpenAiToolCall>>,
    },
    System {
        content: OpenAiMessageContent,
    },
    Tool {
        content: OpenAiMessageContent,
        tool_call_id: String,
    },
    User {
        content: OpenAiMessageContent,
    },
}
