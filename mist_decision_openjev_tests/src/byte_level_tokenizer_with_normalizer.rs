use serde_json::Value;

use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::tiny_openjev_error::TinyOpenJevError;

/// # Errors
///
/// Returns the [`TinyOpenJevError`] of a byte-level tokenizer fixture that cannot be read, is not a JSON object, or cannot be opened with the normalizer.
pub fn byte_level_tokenizer_with_normalizer(
    normalizer: Value,
) -> Result<ModelTokenizer, TinyOpenJevError> {
    TokenizerDocument::read(&tiny_byte_level_tokenizer_path())
        .map_err(TinyOpenJevError::TokenizerFixtureNotReadable)
        .and_then(
            |TokenizerDocument {
                 tokenizer_path,
                 mut json,
             }| {
                json.as_object_mut()
                    .ok_or(TinyOpenJevError::TokenizerFixtureNotAnObject)
                    .map(|fields| fields.insert("normalizer".to_owned(), normalizer))
                    .map(|_replaced_normalizer| TokenizerDocument {
                        tokenizer_path,
                        json,
                    })
            },
        )
        .and_then(|tokenizer_document| {
            ModelTokenizer::new(&tokenizer_document).map_err(TinyOpenJevError::TokenizerNotOpenable)
        })
}
