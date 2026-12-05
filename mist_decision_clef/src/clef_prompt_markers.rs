use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::clef_error::ClefError;

#[derive(Clone, Copy)]
pub struct ClefPromptMarkers {
    pub message_start: u32,
    pub message_end: u32,
    pub think_start: u32,
    pub think_end: u32,
}

impl ClefPromptMarkers {
    pub fn from_tokenizer(tokenizer: &mut MemoizingTokenizer) -> Result<Self, ClefError> {
        let marker_token_ids = ChatMarkerTokenIds::new(tokenizer);
        let token_id = |marker: ChatMarker| {
            marker_token_ids
                .token_id_of(marker)
                .map_err(ClefError::MarkerNotInVocabulary)
        };

        token_id(ChatMarker::MessageStart).and_then(|message_start| {
            token_id(ChatMarker::MessageEnd).and_then(|message_end| {
                token_id(ChatMarker::ThinkStart).and_then(|think_start| {
                    token_id(ChatMarker::ThinkEnd).map(|think_end| Self {
                        message_start,
                        message_end,
                        think_start,
                        think_end,
                    })
                })
            })
        })
    }
}
