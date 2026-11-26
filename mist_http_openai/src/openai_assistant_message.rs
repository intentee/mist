use serde::Serialize;

use crate::openai_assistant_role::OpenAiAssistantRole;
use crate::openai_tool_call::OpenAiToolCall;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiAssistantMessage {
    pub role: OpenAiAssistantRole,
    pub content: String,
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<OpenAiToolCall>,
}
