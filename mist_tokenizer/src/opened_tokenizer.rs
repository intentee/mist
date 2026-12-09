use std::path::Path;

use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::model_tokenizer::ModelTokenizer;
use crate::tokenizer_error::TokenizerError;

#[derive(Debug)]
pub struct OpenedTokenizer {
    pub tokenizer_json: TokenizerJson,
    pub model_tokenizer: ModelTokenizer,
}

impl OpenedTokenizer {
    /// # Errors
    ///
    /// Returns the [`TokenizerError`] of a tokenizer file that cannot be read or that defines no tokenizer.
    pub fn open(tokenizer_path: &Path) -> Result<Self, TokenizerError> {
        TokenizerJson::read(tokenizer_path)
            .map_err(TokenizerError::TokenizerJsonNotRead)
            .and_then(|tokenizer_json| {
                ModelTokenizer::new(&tokenizer_json).map(|model_tokenizer| Self {
                    tokenizer_json,
                    model_tokenizer,
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::OpenedTokenizer;
    use crate::tokenizer_error::TokenizerError;

    #[test]
    fn opening_an_absent_tokenizer_file_fails() {
        assert!(matches!(
            OpenedTokenizer::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("absent.json")),
            Err(TokenizerError::TokenizerJsonNotRead(_))
        ));
    }
}
