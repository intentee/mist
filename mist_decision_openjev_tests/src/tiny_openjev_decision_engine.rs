use mist_decision_openjev::openjev_calibration::OpenJevCalibration;
use mist_decision_openjev::openjev_decision_codec::OpenJevDecisionCodec;
use mist_engine_driver_tests::tiny_decision_engine::TinyDecisionEngine;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::tiny_openjev_error::TinyOpenJevError;

/// # Errors
///
/// Returns the [`TinyOpenJevError`] of a tiny engine, tokenizer or codec that cannot be built.
pub fn tiny_openjev_decision_engine()
-> Result<TinyDecisionEngine<OpenJevDecisionCodec>, TinyOpenJevError> {
    let tokenizer = TokenizerDocument::read(&tiny_byte_level_tokenizer_path())
        .map_err(TinyOpenJevError::TokenizerFixtureNotReadable)
        .and_then(|tokenizer_document| {
            ModelTokenizer::new(&tokenizer_document).map_err(TinyOpenJevError::TokenizerNotOpenable)
        })?;

    Ok(TinyDecisionEngine {
        engine: TinyEngineDriverParts::load_byte_level()
            .and_then(TinyEngineDriverParts::into_engine)
            .map_err(TinyOpenJevError::EngineNotBuildable)?,
        decision_codec: OpenJevDecisionCodec::new(tokenizer, OpenJevCalibration::default())
            .map_err(TinyOpenJevError::CodecNotBuildable)?,
    })
}
