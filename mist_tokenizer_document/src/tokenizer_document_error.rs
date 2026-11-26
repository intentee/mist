use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerDocumentError {
    #[error("the tokenizer file {} cannot be read", tokenizer_path.display())]
    TokenizerFileUnreadable {
        tokenizer_path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the tokenizer file {} is not JSON", tokenizer_path.display())]
    TokenizerFileUnparsable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}
