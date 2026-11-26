use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::kev_error::KevError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KevOptionName {
    pub text: &'static str,
    pub token_ids: Vec<u32>,
}

impl KevOptionName {
    /// # Errors
    ///
    /// Returns [`KevError::FixedPromptTextNotEncodable`] when the tokenizer cannot encode the name.
    pub fn new(tokenizer: &ModelTokenizer, text: &'static str) -> Result<Self, KevError> {
        tokenizer
            .encode(text)
            .map_err(KevError::FixedPromptTextNotEncodable)
            .map(|token_ids| Self { text, token_ids })
    }

    #[must_use]
    pub fn described_text(name: &str, description: &str) -> String {
        format!("{name}: {description}")
    }

    #[must_use]
    pub fn option_piece(&self, description: Option<&str>) -> TextPiece<'_> {
        description.map_or(TextPiece::Encoded(&self.token_ids), |description| {
            TextPiece::Unencoded(Self::described_text(self.text, description))
        })
    }
}
