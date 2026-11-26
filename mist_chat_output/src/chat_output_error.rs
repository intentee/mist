use thiserror::Error;

#[derive(Debug, Error)]
pub enum ChatOutputError {
    #[error(
        "the control token {token_id} appears in the message content, where only a tool call may start"
    )]
    ControlTokenInContent { token_id: u32 },
    #[error(
        "the control token {token_id} appears in the reasoning, which only the think end marker closes"
    )]
    ReasoningInterruptedByControlToken { token_id: u32 },
    #[error(
        "the control token {token_id} appears in a tool call, which only the tool call end marker closes"
    )]
    ToolCallInterruptedByControlToken { token_id: u32 },
}
