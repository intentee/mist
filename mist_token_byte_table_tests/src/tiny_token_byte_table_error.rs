use std::num::TryFromIntError;

use thiserror::Error;

use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_tokenizer_document::tokenizer_document_error::TokenizerDocumentError;

#[derive(Debug, Error)]
pub enum TinyTokenByteTableError {
    #[error("the tiny model's embedding rows do not fit in memory-sized integers")]
    EmbeddingRowsExceedUsize(#[source] TryFromIntError),
    #[error("the tiny tokenizer fixture cannot be read as byte-level tokens")]
    TokenByteTableNotLoadable(#[source] TokenByteTableError),
    #[error("the tiny tokenizer fixture cannot be read")]
    TokenizerDocumentNotReadable(#[source] TokenizerDocumentError),
}
