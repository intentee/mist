use serde::Deserialize;

use crate::tokenizer_json_model::TokenizerJsonModel;

#[derive(Debug, Deserialize)]
pub struct TokenizerJsonModelVocabulary {
    pub model: TokenizerJsonModel,
}
