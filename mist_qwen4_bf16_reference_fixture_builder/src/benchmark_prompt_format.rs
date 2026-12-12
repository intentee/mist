/// Structured prompt format for benchmark fixture encoding without string marker heuristics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BenchmarkPromptFormat {
    RawText(&'static str),
    ChatUserTurn {
        user_text: &'static str,
        close_thinking: bool,
        assistant_prefix: &'static str,
    },
    MultipleChoiceQuestion(&'static str),
}
