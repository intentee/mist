use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_marker_token_id::ChatMarkerTokenId;
use crate::chat_prompt_error::ChatPromptError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatMarkerTokenIds {
    pub message_start: ChatMarkerTokenId,
    pub message_end: ChatMarkerTokenId,
    pub think_start: ChatMarkerTokenId,
    pub think_end: ChatMarkerTokenId,
    pub tool_call_start: ChatMarkerTokenId,
    pub tool_call_end: ChatMarkerTokenId,
    pub tool_response_start: ChatMarkerTokenId,
    pub tool_response_end: ChatMarkerTokenId,
}

impl ChatMarkerTokenIds {
    #[must_use]
    pub fn new(tokenizer: &ModelTokenizer) -> Self {
        Self {
            message_start: ChatMarkerTokenId::of_marker(ChatMarker::MessageStart, tokenizer),
            message_end: ChatMarkerTokenId::of_marker(ChatMarker::MessageEnd, tokenizer),
            think_start: ChatMarkerTokenId::of_marker(ChatMarker::ThinkStart, tokenizer),
            think_end: ChatMarkerTokenId::of_marker(ChatMarker::ThinkEnd, tokenizer),
            tool_call_start: ChatMarkerTokenId::of_marker(ChatMarker::ToolCallStart, tokenizer),
            tool_call_end: ChatMarkerTokenId::of_marker(ChatMarker::ToolCallEnd, tokenizer),
            tool_response_start: ChatMarkerTokenId::of_marker(
                ChatMarker::ToolResponseStart,
                tokenizer,
            ),
            tool_response_end: ChatMarkerTokenId::of_marker(ChatMarker::ToolResponseEnd, tokenizer),
        }
    }

    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] when the marker is not one token of the vocabulary.
    pub const fn token_id_of(&self, marker: ChatMarker) -> Result<u32, ChatPromptError> {
        match self.marker_token_id(marker) {
            ChatMarkerTokenId::InVocabulary { token_id } => Ok(token_id),
            ChatMarkerTokenId::NotInVocabulary => {
                Err(ChatPromptError::MarkerNotInVocabulary { marker })
            }
        }
    }

    const fn marker_token_id(&self, marker: ChatMarker) -> ChatMarkerTokenId {
        match marker {
            ChatMarker::MessageStart => self.message_start,
            ChatMarker::MessageEnd => self.message_end,
            ChatMarker::ThinkStart => self.think_start,
            ChatMarker::ThinkEnd => self.think_end,
            ChatMarker::ToolCallStart => self.tool_call_start,
            ChatMarker::ToolCallEnd => self.tool_call_end,
            ChatMarker::ToolResponseStart => self.tool_response_start,
            ChatMarker::ToolResponseEnd => self.tool_response_end,
        }
    }
}
