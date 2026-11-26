use mist_decision_decision2::decision2_prompt_encoder::Decision2PromptEncoder;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::tiny_decision2_error::TinyDecision2Error;

/// # Errors
///
/// Returns the [`TinyDecision2Error`] of a byte-level tokenizer fixture that cannot be read, opened or encode the Decision-2.0 suffix.
pub fn tiny_decision2_prompt_encoder() -> Result<Decision2PromptEncoder, TinyDecision2Error> {
    TokenizerDocument::read(&tiny_byte_level_tokenizer_path())
        .map_err(TinyDecision2Error::TokenizerDocumentNotReadable)
        .and_then(|tokenizer_document| {
            ModelTokenizer::new(&tokenizer_document)
                .map_err(TinyDecision2Error::TokenizerNotOpenable)
        })
        .and_then(|tokenizer| {
            Decision2PromptEncoder::new(tokenizer).map_err(TinyDecision2Error::Decision2)
        })
}
