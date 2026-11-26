#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatMarker {
    MessageStart,
    MessageEnd,
    ThinkStart,
    ThinkEnd,
    ToolCallStart,
    ToolCallEnd,
    ToolResponseStart,
    ToolResponseEnd,
}

impl ChatMarker {
    #[must_use]
    pub const fn token_text(self) -> &'static str {
        match self {
            Self::MessageStart => "<|im_start|>",
            Self::MessageEnd => "<|im_end|>",
            Self::ThinkStart => "<think>",
            Self::ThinkEnd => "</think>",
            Self::ToolCallStart => "<tool_call>",
            Self::ToolCallEnd => "</tool_call>",
            Self::ToolResponseStart => "<tool_response>",
            Self::ToolResponseEnd => "</tool_response>",
        }
    }
}
