use serde::Serialize;

use crate::openai_tool_call::OpenAiToolCall;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiToolCallDelta {
    pub index: usize,
    #[serde(flatten)]
    pub tool_call: OpenAiToolCall,
}
