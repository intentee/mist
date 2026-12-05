use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::chat_marker::ChatMarker;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatMarkerLookup {
    InVocabulary { token_id: u32 },
    NotInVocabulary,
}

impl ChatMarkerLookup {
    #[must_use]
    pub fn of_marker(marker: ChatMarker, tokenizer: &mut MemoizingTokenizer) -> Self {
        tokenizer
            .find_token_id(marker.token_text())
            .map_or(Self::NotInVocabulary, |token_id| Self::InVocabulary {
                token_id,
            })
    }
}
