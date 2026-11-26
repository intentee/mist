use thiserror::Error;

#[derive(Debug, Error)]
pub enum Qwen3_5ChatPromptRendererError {
    #[error("the conversation has no messages")]
    NoMessages,
    #[error("the conversation has no user message")]
    NoUserMessage,
    #[error("the system message at position {index} is not the first message")]
    SystemMessageNotFirst { index: usize },
    #[error(
        "the tool response at position {index} starts a run of tool responses that does not directly follow an assistant message"
    )]
    ToolResponseNotDirectlyAfterAssistant { index: usize },
}
