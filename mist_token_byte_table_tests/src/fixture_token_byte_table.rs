use std::path::Path;

use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::tiny_token_byte_table_error::TinyTokenByteTableError;

/// # Errors
///
/// Returns the [`TinyTokenByteTableError`] of a tokenizer fixture that cannot be read as byte-level tokens for the architecture's embedding rows.
pub fn fixture_token_byte_table(
    tokenizer_path: &Path,
    &Qwen3_5Architecture { embedding_rows, .. }: &Qwen3_5Architecture,
) -> Result<TokenByteTable, TinyTokenByteTableError> {
    usize::try_from(embedding_rows)
        .map_err(TinyTokenByteTableError::EmbeddingRowsExceedUsize)
        .and_then(|logit_count| {
            TokenizerDocument::read(tokenizer_path)
                .map_err(TinyTokenByteTableError::TokenizerDocumentNotReadable)
                .and_then(|tokenizer_document| {
                    TokenByteTable::new(&tokenizer_document, logit_count)
                        .map_err(TinyTokenByteTableError::TokenByteTableNotLoadable)
                })
        })
}
