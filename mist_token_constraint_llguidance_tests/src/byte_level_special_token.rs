#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteLevelSpecialToken {
    ToolCallStart,
    ToolCallEnd,
    ThinkEnd,
    MessageEnd,
}

impl ByteLevelSpecialToken {
    /// Every marker, in the order `byte_level_vocabulary_factory` appends them after the 256 single-byte tokens, so the order fixes their ids.
    pub const ALL: [Self; 4] = [
        Self::ToolCallStart,
        Self::ToolCallEnd,
        Self::ThinkEnd,
        Self::MessageEnd,
    ];

    /// The marker's id in the vocabulary of `byte_level_vocabulary_factory`: the 256 single-byte tokens take ids 0 to 255, and the markers follow in the order of [`Self::ALL`].
    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::ToolCallStart => 256,
            Self::ToolCallEnd => 257,
            Self::ThinkEnd => 258,
            Self::MessageEnd => 259,
        }
    }

    /// The marker's text, spelled as the added token of Qwen3.5's published `tokenizer.json` (`Qwen/Qwen3.5-0.8B` at `2fc06364`).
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
