use crate::qwen_retained_history_reasoning::QwenRetainedHistoryReasoning;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenChatDialect {
    Qwen3_5,
    Qwen3_8,
}

impl QwenChatDialect {
    #[must_use]
    pub const fn retained_history_reasoning(self) -> QwenRetainedHistoryReasoning {
        match self {
            Self::Qwen3_5 => QwenRetainedHistoryReasoning::AfterLastUserMessage,
            Self::Qwen3_8 => QwenRetainedHistoryReasoning::EveryAssistantMessage,
        }
    }
}
