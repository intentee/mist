use serde::Deserialize;

use crate::tokenizer_model::TokenizerModel;

#[derive(Debug, Deserialize)]
pub struct TokenizerVocabulary {
    pub model: TokenizerModel,
}
