use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde_json::Value;

use crate::tokenizer_document_error::TokenizerDocumentError;

#[derive(Debug)]
pub struct TokenizerDocument {
    pub tokenizer_path: PathBuf,
    pub json: Value,
}

impl TokenizerDocument {
    /// # Errors
    ///
    /// Returns the [`TokenizerDocumentError`] of a tokenizer file that cannot be read or is not JSON.
    pub fn read(tokenizer_path: &Path) -> Result<Self, TokenizerDocumentError> {
        fs::read(tokenizer_path)
            .map_err(|source| TokenizerDocumentError::TokenizerFileUnreadable {
                tokenizer_path: tokenizer_path.to_path_buf(),
                source,
            })
            .and_then(|tokenizer_bytes| {
                serde_json::from_slice(&tokenizer_bytes)
                    .map(|json| Self {
                        tokenizer_path: tokenizer_path.to_path_buf(),
                        json,
                    })
                    .map_err(|source| TokenizerDocumentError::TokenizerFileUnparsable {
                        tokenizer_path: tokenizer_path.to_path_buf(),
                        source,
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::TokenizerDocument;
    use crate::tokenizer_document_error::TokenizerDocumentError;

    #[test]
    fn missing_tokenizer_file_is_unreadable() {
        assert!(matches!(
            TokenizerDocument::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("absent.json")),
            Err(TokenizerDocumentError::TokenizerFileUnreadable { .. })
        ));
    }

    #[test]
    fn tokenizer_file_that_is_not_json_is_unparsable() {
        assert!(matches!(
            TokenizerDocument::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")),
            Err(TokenizerDocumentError::TokenizerFileUnparsable { .. })
        ));
    }
}
