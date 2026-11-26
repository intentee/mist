use std::slice;

use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_reference_model_qwen3_5::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_tiny_decision_engine_fixture::tiny_decision_engine::TinyDecisionEngine;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::tiny_clef::TinyClef;
use crate::tiny_clef_checkpoint::TinyClefCheckpoint;
use crate::tiny_clef_error::TinyClefError;

/// # Errors
///
/// Returns the [`TinyClefError`] of a tiny Clef backbone, head, tokenizer or engine that cannot be built.
pub fn tiny_clef_decision_engine() -> Result<TinyDecisionEngine<ClefDecisionCodec>, TinyClefError> {
    let tiny_clef = TinyClef::default();
    let TinyClefCheckpoint {
        backbone_shard,
        head_shard,
    } = TinyClefCheckpoint::write(&tiny_clef)?;
    let backbone_shard_paths = slice::from_ref(&backbone_shard.path);
    let Qwen3_5ReferenceModel { transformer } =
        Qwen3_5ReferenceModel::load(&tiny_clef.architecture, backbone_shard_paths)
            .map_err(TinyClefError::ModelNotLoadable)?;
    let backbone_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &tiny_clef.architecture,
        backbone_shard_paths,
    )
    .map_err(TinyClefError::BackboneNotValidated)?;

    Ok(TinyDecisionEngine {
        engine: TinyEngineDriverParts::for_byte_level_transformer(
            transformer,
            tiny_byte_level_capacity_plan(),
        )
        .and_then(TinyEngineDriverParts::into_engine)
        .map_err(TinyClefError::EngineNotBuildable)?,
        decision_codec: TokenizerJson::read(&tiny_byte_level_tokenizer_path())
            .map_err(TinyClefError::TokenizerJsonNotReadable)
            .and_then(|tokenizer_json| {
                ModelTokenizer::new(&tokenizer_json).map_err(TinyClefError::TokenizerNotOpenable)
            })
            .and_then(|tokenizer| {
                ClefDecisionCodec::read(
                    &tiny_clef,
                    &backbone_checkpoint,
                    slice::from_ref(&head_shard.path),
                    tokenizer,
                )
                .map_err(TinyClefError::Clef)
            })?,
    })
}
