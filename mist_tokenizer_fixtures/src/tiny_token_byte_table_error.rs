use std::num::TryFromIntError;

use thiserror::Error;

use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_tokenizer_json_file::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum TinyTokenByteTableError {
    #[error("the tiny model's embedding row count does not fit usize")]
    EmbeddingRowCountExceedsUsize(#[source] TryFromIntError),
    #[error("the tiny tokenizer fixture cannot be read as byte-level tokens")]
    TokenByteTableNotLoadable(#[source] TokenByteTableError),
    #[error("the tiny tokenizer fixture cannot be read")]
    TokenizerJsonNotReadable(#[source] TokenizerJsonError),
}
