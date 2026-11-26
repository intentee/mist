use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::text_piece::TextPiece;
use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::clef_error::ClefError;

pub enum ClefPromptPiece<'codec> {
    Instructions(String),
    OptionPayload(TextPiece<'codec>),
    State(String),
    Structure(TextPiece<'codec>),
}

impl ClefPromptPiece<'_> {
    pub fn token_ids(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer,
        text_not_encodable: fn(TokenizerError) -> ClefError,
    ) -> Result<Vec<u32>, ClefError> {
        match self {
            Self::Instructions(text) | Self::State(text) => memoizing_tokenizer.encode(text),
            Self::OptionPayload(text_piece) | Self::Structure(text_piece) => {
                text_piece.token_ids(memoizing_tokenizer)
            }
        }
        .map_err(text_not_encodable)
    }
}
