use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;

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
    pub fn new(marker_token_ids: &ChatMarkerTokenIds) -> Result<Self, ChatOutputError> {
        marker_token_ids
            .token_id_of(ChatMarker::ThinkEnd)
            .and_then(|think_end| {
                marker_token_ids
                    .token_id_of(ChatMarker::ToolCallStart)
                    .and_then(|tool_call_start| {
                        marker_token_ids
                            .token_id_of(ChatMarker::ToolCallEnd)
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
