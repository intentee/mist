use crate::memoizing_tokenizer::MemoizingTokenizer;
use crate::tokenizer_error::TokenizerError;

pub enum TextPiece<'encoded> {
    Encoded(&'encoded [u32]),
    Unencoded(String),
}

impl TextPiece<'_> {
    /// # Errors
    ///
    /// Returns the [`TokenizerError`] of an unencoded text the tokenizer cannot encode.
    pub fn token_ids(
        &self,
        memoizing_tokenizer: &mut MemoizingTokenizer,
    ) -> Result<Vec<u32>, TokenizerError> {
        match self {
            Self::Encoded(token_ids) => Ok(token_ids.to_vec()),
            Self::Unencoded(text) => memoizing_tokenizer.encode(text),
        }
    }
}
