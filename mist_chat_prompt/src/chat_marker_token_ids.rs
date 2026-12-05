use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_marker_lookup::ChatMarkerLookup;
use crate::chat_prompt_error::ChatPromptError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatMarkerTokenIds {
    pub message_start: ChatMarkerLookup,
    pub message_end: ChatMarkerLookup,
    pub think_start: ChatMarkerLookup,
    pub think_end: ChatMarkerLookup,
    pub tool_call_start: ChatMarkerLookup,
    pub tool_call_end: ChatMarkerLookup,
    pub tool_response_start: ChatMarkerLookup,
    pub tool_response_end: ChatMarkerLookup,
}

impl ChatMarkerTokenIds {
    #[must_use]
    pub fn new(tokenizer: &mut MemoizingTokenizer) -> Self {
        Self {
            message_start: ChatMarkerLookup::of_marker(ChatMarker::MessageStart, tokenizer),
            message_end: ChatMarkerLookup::of_marker(ChatMarker::MessageEnd, tokenizer),
            think_start: ChatMarkerLookup::of_marker(ChatMarker::ThinkStart, tokenizer),
            think_end: ChatMarkerLookup::of_marker(ChatMarker::ThinkEnd, tokenizer),
            tool_call_start: ChatMarkerLookup::of_marker(ChatMarker::ToolCallStart, tokenizer),
            tool_call_end: ChatMarkerLookup::of_marker(ChatMarker::ToolCallEnd, tokenizer),
            tool_response_start: ChatMarkerLookup::of_marker(
                ChatMarker::ToolResponseStart,
                tokenizer,
            ),
            tool_response_end: ChatMarkerLookup::of_marker(ChatMarker::ToolResponseEnd, tokenizer),
        }
    }

    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] when the marker is not one token of the vocabulary.
    pub const fn token_id_of(&self, marker: ChatMarker) -> Result<u32, ChatPromptError> {
        match self.marker_token_id(marker) {
            ChatMarkerLookup::InVocabulary { token_id } => Ok(token_id),
            ChatMarkerLookup::NotInVocabulary => {
                Err(ChatPromptError::MarkerNotInVocabulary { marker })
            }
        }
    }

    const fn marker_token_id(&self, marker: ChatMarker) -> ChatMarkerLookup {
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
