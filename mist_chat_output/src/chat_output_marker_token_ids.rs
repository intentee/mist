use mist_chat_prompt::chat_marker::ChatMarker;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_output_error::ChatOutputError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatOutputMarkerTokenIds {
    pub think_end: u32,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
}

impl ChatOutputMarkerTokenIds {
    /// # Errors
    ///
    /// Returns [`ChatOutputError::MarkerNotInVocabulary`] when the tokenizer lacks a marker that splits chat output.
    pub fn new(tokenizer: &ModelTokenizer) -> Result<Self, ChatOutputError> {
        ChatMarker::ThinkEnd
            .token_id(tokenizer)
            .and_then(|think_end| {
                ChatMarker::ToolCallStart
                    .token_id(tokenizer)
                    .and_then(|tool_call_start| {
                        ChatMarker::ToolCallEnd
                            .token_id(tokenizer)
                            .map(|tool_call_end| Self {
                                think_end,
                                tool_call_start,
                                tool_call_end,
                            })
                    })
            })
            .map_err(ChatOutputError::MarkerNotInVocabulary)
    }
}
