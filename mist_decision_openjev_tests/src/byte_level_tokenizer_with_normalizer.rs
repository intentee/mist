use serde_json::Value;

use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::tiny_openjev_error::TinyOpenJevError;

/// # Errors
///
/// Returns the [`TinyOpenJevError`] of a byte-level tokenizer fixture that cannot be read, is not a JSON object, or cannot be opened with the normalizer.
pub fn byte_level_tokenizer_with_normalizer(
    normalizer: Value,
) -> Result<ModelTokenizer, TinyOpenJevError> {
    TokenizerJson::read(&tiny_byte_level_tokenizer_path())
        .map_err(TinyOpenJevError::TokenizerFixtureNotReadable)
        .and_then(
            |TokenizerJson {
                 tokenizer_path,
                 mut value,
             }| {
                value
                    .as_object_mut()
                    .ok_or(TinyOpenJevError::TokenizerFixtureNotAnObject)
                    .map(|fields| fields.insert("normalizer".to_owned(), normalizer))
                    .map(|_replaced_normalizer| TokenizerJson {
                        tokenizer_path,
                        value,
                    })
            },
        )
        .and_then(|tokenizer_json| {
            ModelTokenizer::new(&tokenizer_json).map_err(TinyOpenJevError::TokenizerNotOpenable)
        })
}
