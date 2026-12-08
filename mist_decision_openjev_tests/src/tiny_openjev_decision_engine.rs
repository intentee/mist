use mist_decision_openjev::openjev_decision_codec::OpenJevDecisionCodec;
use mist_decision_openjev::openjev_model_variant::OpenJevModelVariant;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_tiny_decision_engine_fixture::tiny_decision_engine::TinyDecisionEngine;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::tiny_openjev_error::TinyOpenJevError;

/// # Errors
///
/// Returns the [`TinyOpenJevError`] of a tiny engine, tokenizer or codec that cannot be built.
pub fn tiny_openjev_decision_engine()
-> Result<TinyDecisionEngine<OpenJevDecisionCodec>, TinyOpenJevError> {
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .map(
            |OpenedTokenizer {
                 model_tokenizer, ..
             }| model_tokenizer,
        )
        .map_err(TinyOpenJevError::TokenizerNotOpenable)?;

    Ok(TinyDecisionEngine {
        engine: TinyEngineThreadParts::load_byte_level()
            .and_then(TinyEngineThreadParts::into_engine)
            .map_err(TinyOpenJevError::EngineNotBuildable)?,
        decision_codec: OpenJevDecisionCodec::new(
            tokenizer,
            OpenJev1_1Fp4::default().calibration(),
        )
        .map_err(TinyOpenJevError::CodecNotBuildable)?,
    })
}
