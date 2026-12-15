use serde::Deserialize;

use crate::openai_message_content::OpenAiMessageContent;
use crate::openai_tool_call::OpenAiToolCall;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiChatMessage {
    Assistant {
        content: Option<OpenAiMessageContent>,
        name: Option<String>,
        reasoning: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<OpenAiToolCall>>,
    },
    Developer {
        content: OpenAiMessageContent,
        name: Option<String>,
    },
    System {
        content: OpenAiMessageContent,
        name: Option<String>,
    },
    Tool {
        content: OpenAiMessageContent,
        name: Option<String>,
        tool_call_id: String,
    },
    User {
        content: OpenAiMessageContent,
        name: Option<String>,
    },
}
