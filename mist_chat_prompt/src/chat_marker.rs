use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_prompt_error::ChatPromptError;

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
    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] when the marker is not exactly one token of the vocabulary.
    pub fn token_id(self, tokenizer: &ModelTokenizer) -> Result<u32, ChatPromptError> {
        tokenizer
            .token_id(self.token_text())
            .map_err(ChatPromptError::MarkerNotInVocabulary)
    }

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
