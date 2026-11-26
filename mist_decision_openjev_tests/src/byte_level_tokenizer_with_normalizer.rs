use std::fs;

use serde_json::Map;
use serde_json::Value;

use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

use crate::tiny_openjev_error::TinyOpenJevError;

/// # Errors
///
/// Returns the [`TinyOpenJevError`] of a byte-level tokenizer fixture that cannot be read, given the normalizer, written or opened.
pub fn byte_level_tokenizer_with_normalizer(
    normalizer: Value,
) -> Result<ModelTokenizer, TinyOpenJevError> {
    fs::read(tiny_byte_level_tokenizer_path())
        .map_err(TinyOpenJevError::TokenizerFixtureNotReadable)
        .and_then(|bytes| {
            serde_json::from_slice::<Map<String, Value>>(&bytes)
                .map_err(TinyOpenJevError::TokenizerFixtureNotParsable)
        })
        .and_then(|mut tokenizer_document| {
            tokenizer_document.insert("normalizer".to_owned(), normalizer);

            serde_json::to_vec(&tokenizer_document)
                .map_err(TinyOpenJevError::TokenizerFixtureNotParsable)
        })
        .and_then(|bytes| {
            WrittenTemporaryFile::write("tokenizer.json", &bytes)
                .map_err(TinyOpenJevError::TokenizerNotWritable)
        })
        .and_then(|WrittenTemporaryFile { path, .. }| {
            ModelTokenizer::open(&path).map_err(TinyOpenJevError::TokenizerNotOpenable)
        })
}
