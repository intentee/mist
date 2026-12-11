use std::path::Path;

use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::tiny_token_byte_table_error::TinyTokenByteTableError;

/// # Errors
///
/// Returns the [`TinyTokenByteTableError`] of a tokenizer fixture that cannot be read as byte-level tokens for the architecture's embedding rows.
pub fn fixture_token_byte_table(
    tokenizer_path: &Path,
    &SyntheticDecoderSpec { embedding_rows, .. }: &SyntheticDecoderSpec,
) -> Result<TokenByteTable, TinyTokenByteTableError> {
    usize::try_from(embedding_rows.get())
        .map_err(TinyTokenByteTableError::EmbeddingRowCountExceedsUsize)
        .and_then(|logit_count| {
            TokenizerJson::read(tokenizer_path)
                .map_err(TinyTokenByteTableError::TokenizerJsonNotReadable)
                .and_then(|tokenizer_json| {
                    TokenByteTable::new(&tokenizer_json, logit_count)
                        .map_err(TinyTokenByteTableError::TokenByteTableNotLoadable)
                })
        })
}
