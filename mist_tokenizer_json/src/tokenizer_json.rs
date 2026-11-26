use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde_json::Value;

use crate::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug)]
pub struct TokenizerJson {
    pub tokenizer_path: PathBuf,
    pub value: Value,
}

impl TokenizerJson {
    /// # Errors
    ///
    /// Returns the [`TokenizerJsonError`] of a tokenizer file that cannot be read or is not JSON.
    pub fn read(tokenizer_path: &Path) -> Result<Self, TokenizerJsonError> {
        fs::read(tokenizer_path)
            .map_err(|source| TokenizerJsonError::TokenizerFileUnreadable {
                tokenizer_path: tokenizer_path.to_path_buf(),
                source,
            })
            .and_then(|tokenizer_bytes| {
                serde_json::from_slice(&tokenizer_bytes)
                    .map(|value| Self {
                        tokenizer_path: tokenizer_path.to_path_buf(),
                        value,
                    })
                    .map_err(|source| TokenizerJsonError::TokenizerFileUnparsable {
                        tokenizer_path: tokenizer_path.to_path_buf(),
                        source,
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::TokenizerJson;
    use crate::tokenizer_json_error::TokenizerJsonError;

    #[test]
    fn missing_tokenizer_file_is_unreadable() {
        assert!(matches!(
            TokenizerJson::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("absent.json")),
            Err(TokenizerJsonError::TokenizerFileUnreadable { .. })
        ));
    }

    #[test]
    fn tokenizer_file_that_is_not_json_is_unparsable() {
        assert!(matches!(
            TokenizerJson::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")),
            Err(TokenizerJsonError::TokenizerFileUnparsable { .. })
        ));
    }
}
