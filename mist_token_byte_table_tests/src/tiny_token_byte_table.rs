use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_token_byte_table::token_byte_table::TokenByteTable;

use crate::fixture_token_byte_table::fixture_token_byte_table;
use crate::tiny_token_byte_table_error::TinyTokenByteTableError;
use crate::tiny_tokenizer_path::tiny_tokenizer_path;

/// # Errors
///
/// Returns the [`TinyTokenByteTableError`] of a tiny tokenizer fixture that cannot be read as byte-level tokens for the tiny model's embedding rows.
pub fn tiny_token_byte_table() -> Result<TokenByteTable, TinyTokenByteTableError> {
    fixture_token_byte_table(&tiny_tokenizer_path(), &tiny_qwen3_5_architecture())
}
