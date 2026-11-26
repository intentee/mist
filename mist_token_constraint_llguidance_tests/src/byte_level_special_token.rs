#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteLevelSpecialToken {
    ToolCallStart,
    ToolCallEnd,
    ThinkEnd,
    MessageEnd,
}

impl ByteLevelSpecialToken {
    pub const ALL: [Self; 4] = [
        Self::ToolCallStart,
        Self::ToolCallEnd,
        Self::ThinkEnd,
        Self::MessageEnd,
    ];

    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::ToolCallStart => 256,
            Self::ToolCallEnd => 257,
            Self::ThinkEnd => 258,
            Self::MessageEnd => 259,
        }
    }

    #[must_use]
    pub const fn token_text(self) -> &'static str {
        match self {
            Self::ToolCallStart => "<tool_call>",
            Self::ToolCallEnd => "</tool_call>",
            Self::ThinkEnd => "</think>",
            Self::MessageEnd => "<|im_end|>",
        }
    }
}
