#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenRetainedHistoryReasoning {
    AfterLastUserMessage,
    EveryAssistantMessage,
}
