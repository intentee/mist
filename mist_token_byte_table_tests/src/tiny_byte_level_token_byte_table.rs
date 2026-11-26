use mist_model_architecture_qwen3_5_tests::tiny_byte_level_qwen3_5_architecture::tiny_byte_level_qwen3_5_architecture;
use mist_token_byte_table::token_byte_table::TokenByteTable;

use crate::fixture_token_byte_table::fixture_token_byte_table;
use crate::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use crate::tiny_token_byte_table_error::TinyTokenByteTableError;

/// # Errors
///
/// Returns the [`TinyTokenByteTableError`] of the byte-level tokenizer fixture that cannot be read for the byte-level tiny model's embedding rows.
pub fn tiny_byte_level_token_byte_table() -> Result<TokenByteTable, TinyTokenByteTableError> {
    fixture_token_byte_table(
        &tiny_byte_level_tokenizer_path(),
        &tiny_byte_level_qwen3_5_architecture(),
    )
}
