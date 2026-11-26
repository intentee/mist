use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatMarkerTokenId {
    InVocabulary { token_id: u32 },
    NotInVocabulary,
}

impl ChatMarkerTokenId {
    #[must_use]
    pub fn of_marker(marker: ChatMarker, tokenizer: &ModelTokenizer) -> Self {
        tokenizer
            .vocabulary_token_id(marker.token_text())
            .map_or(Self::NotInVocabulary, |token_id| Self::InVocabulary {
                token_id,
            })
    }
}
