use serde::Serialize;

use crate::openai_assistant_role::OpenAiAssistantRole;
use crate::openai_tool_call_delta::OpenAiToolCallDelta;

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OpenAiChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<OpenAiAssistantRole>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<OpenAiToolCallDelta>,
}
