use std::slice;

use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef::clef_joint_head::ClefJointHead;
use mist_decision_clef::clef_output_embeddings::ClefOutputEmbeddings;
use mist_engine_driver_tests::tiny_decision_engine::TinyDecisionEngine;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_reference_model_qwen3_5::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::tiny_clef_error::TinyClefError;
use crate::tiny_clef_head_layout::tiny_clef_head_layout;
use crate::tiny_untied_byte_level_architecture::tiny_untied_byte_level_architecture;

/// # Errors
///
/// Returns the [`TinyClefError`] of a tiny Clef backbone, head, tokenizer or engine that cannot be built.
pub fn tiny_clef_decision_engine() -> Result<TinyDecisionEngine<ClefDecisionCodec>, TinyClefError> {
    let architecture = tiny_untied_byte_level_architecture();
    let backbone_shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&architecture)
            .map_err(TinyClefError::ShardNotGenerated)?,
    )
    .map_err(TinyClefError::ShardNotWritten)?;
    let head_shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 3 }
            .generate_contents(&tiny_clef_head_layout())
            .map_err(TinyClefError::ShardNotGenerated)?,
    )
    .map_err(TinyClefError::ShardNotWritten)?;
    let backbone_shard_paths = slice::from_ref(&backbone_shard.path);
    let tokenizer = ModelTokenizer::open(&tiny_byte_level_tokenizer_path())
        .map_err(TinyClefError::TokenizerNotOpenable)?;
    let Qwen3_5ReferenceModel { transformer } =
        Qwen3_5ReferenceModel::load(&architecture, backbone_shard_paths)
            .map_err(TinyClefError::ModelNotLoadable)?;

    Ok(TinyDecisionEngine {
        engine: TinyEngineDriverParts::for_byte_level_transformer(
            transformer,
            tiny_byte_level_capacity_plan(),
        )
        .and_then(TinyEngineDriverParts::into_engine)
        .map_err(TinyClefError::EngineNotBuildable)?,
        decision_codec: ClefDecisionCodec::new(
            tokenizer,
            ClefJointHead::read(slice::from_ref(&head_shard.path), tiny_clef_head_layout())
                .map_err(TinyClefError::Clef)?,
            ClefOutputEmbeddings::read(&architecture, backbone_shard_paths)
                .map_err(TinyClefError::Clef)?,
        )
        .map_err(TinyClefError::Clef)?,
    })
}
