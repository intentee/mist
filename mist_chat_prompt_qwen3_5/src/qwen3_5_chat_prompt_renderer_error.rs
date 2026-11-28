use thiserror::Error;

use mist_chat_prompt::reasoning_effort::ReasoningEffort;

use crate::qwen3_5_chat_dialect::Qwen3_5ChatDialect;

#[derive(Debug, Error)]
pub enum Qwen3_5ChatPromptRendererError {
    #[error("the conversation has no messages")]
    NoMessages,
    #[error("the conversation has no user message")]
    NoUserMessage,
    #[error(
        "the {dialect:?} chat template declares no reasoning effort, so {reasoning_effort:?} cannot be requested"
    )]
    ReasoningEffortUnsupportedByDialect {
        dialect: Qwen3_5ChatDialect,
        reasoning_effort: ReasoningEffort,
    },
    #[error("the system message at position {index} is not the first message")]
    SystemMessageNotFirst { index: usize },
    #[error(
        "the {dialect:?} chat template requires a reasoning effort whenever thinking is enabled"
    )]
    ThinkingWithoutReasoningEffort { dialect: Qwen3_5ChatDialect },
    #[error(
        "the tool response at position {index} starts a run of tool responses that does not directly follow an assistant message"
    )]
    ToolResponseNotDirectlyAfterAssistant { index: usize },
}
