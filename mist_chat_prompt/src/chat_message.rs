use mist_tool_call::tool_call::ToolCall;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatMessage {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        content: String,
        reasoning: String,
        tool_calls: Vec<ToolCall>,
    },
    ToolResponse {
        content: String,
    },
}
