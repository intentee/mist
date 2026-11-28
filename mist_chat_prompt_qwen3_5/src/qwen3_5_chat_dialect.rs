use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;

use crate::constants::QWEN3_8_LOW_REASONING_INSTRUCTIONS;
use crate::constants::QWEN3_8_XHIGH_REASONING_INSTRUCTIONS;
use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;
use crate::qwen3_5_history_reasoning::Qwen3_5HistoryReasoning;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5ChatDialect {
    Qwen3_5,
    Qwen3_8,
}

impl Qwen3_5ChatDialect {
    #[must_use]
    pub const fn history_reasoning(self) -> Qwen3_5HistoryReasoning {
        match self {
            Self::Qwen3_5 => Qwen3_5HistoryReasoning::AfterLastUserMessage,
            Self::Qwen3_8 => Qwen3_5HistoryReasoning::EveryAssistantMessage,
        }
    }

    /// # Errors
    ///
    /// Returns [`Qwen3_5ChatPromptRendererError::ReasoningEffortUnsupportedByDialect`] for a reasoning effort the dialect has no instructions for, or [`Qwen3_5ChatPromptRendererError::ThinkingWithoutReasoningEffort`] for thinking without the reasoning effort the dialect requires.
    pub const fn reasoning_instructions(
        self,
        thinking_mode: ThinkingMode,
    ) -> Result<Option<&'static str>, Qwen3_5ChatPromptRendererError> {
        match self {
            Self::Qwen3_5 => match thinking_mode {
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
                | ThinkingMode::Disabled => Ok(None),
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(reasoning_effort)) => Err(
                    Qwen3_5ChatPromptRendererError::ReasoningEffortUnsupportedByDialect {
                        dialect: self,
                        reasoning_effort,
                    },
                ),
            },
            Self::Qwen3_8 => match thinking_mode {
                ThinkingMode::Disabled
                | ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Medium,
                )) => Ok(None),
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)) => {
                    Ok(Some(QWEN3_8_LOW_REASONING_INSTRUCTIONS))
                }
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Xhigh,
                )) => Ok(Some(QWEN3_8_XHIGH_REASONING_INSTRUCTIONS)),
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested) => Err(
                    Qwen3_5ChatPromptRendererError::ThinkingWithoutReasoningEffort {
                        dialect: self,
                    },
                ),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;

    use super::Qwen3_5ChatDialect;
    use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;

    #[test]
    fn qwen3_8_thinking_without_a_reasoning_effort_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatDialect::Qwen3_8.reasoning_instructions(ThinkingMode::Enabled(
                ReasoningEffortRequest::NotRequested
            )),
            Err(
                Qwen3_5ChatPromptRendererError::ThinkingWithoutReasoningEffort {
                    dialect: Qwen3_5ChatDialect::Qwen3_8
                }
            )
        ));
    }
}
