use crate::openai_chat_message::OpenAiChatMessage;
use crate::openai_tool_call::OpenAiToolCall;

/// Lightweight tool-call role and ID summary extracted from an [`OpenAiChatMessage`] without cloning message text.
pub enum ToolCallTurn {
    Assistant { tool_call_ids: Vec<String> },
    Tool { tool_call_id: String },
    Other,
}

impl ToolCallTurn {
    pub fn from_message(message: &OpenAiChatMessage) -> Self {
        match message {
            OpenAiChatMessage::Assistant { tool_calls, .. } => Self::Assistant {
                tool_call_ids: tool_calls
                    .iter()
                    .flatten()
                    .map(|OpenAiToolCall::Function { id, .. }| id.clone())
                    .collect(),
            },
            OpenAiChatMessage::Tool { tool_call_id, .. } => Self::Tool {
                tool_call_id: tool_call_id.clone(),
            },
            OpenAiChatMessage::Developer { .. }
            | OpenAiChatMessage::System { .. }
            | OpenAiChatMessage::User { .. } => Self::Other,
        }
    }
}
