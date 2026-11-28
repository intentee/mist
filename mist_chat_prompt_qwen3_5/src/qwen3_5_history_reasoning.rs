#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5HistoryReasoning {
    AfterLastUserMessage,
    EveryAssistantMessage,
}
