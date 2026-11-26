#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatOutputPiece {
    Content { text: String },
    Reasoning { text: String },
    ReasoningEnd,
    ToolCallEnd,
    ToolCallStart,
    ToolCallText { text: String },
}
