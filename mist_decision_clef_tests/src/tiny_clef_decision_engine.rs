use std::slice;

use mist_backend_reference::reference_hidden_state_readout::ReferenceHiddenStateReadout;
use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_readout_program_reference::reference_readout_program::ReferenceReadoutProgram;
use mist_reference_model_qwen3_5::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_tiny_decision_engine_fixture::tiny_decision_engine::TinyDecisionEngine;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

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
    let DecoderLayoutAndTensorSchemas {
        tensor_schemas: backbone_tensor_schemas,
        ..
    } = tiny_clef
        .architecture
        .checked_decoder_layout_and_tensor_schemas()
        .ok_or(TinyClefError::BackboneLayoutAndSchemasNotDerivable)?;
    let backbone_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &backbone_tensor_schemas,
        backbone_shard_paths,
    )
    .map_err(TinyClefError::BackboneNotValidated)?;
    let head_tensor_schemas = tiny_clef
        .head_layout
        .checked_tensor_schemas()
        .ok_or(TinyClefError::HeadSchemaArithmeticOverflow)?;
    let head_checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &head_tensor_schemas,
        slice::from_ref(&head_shard.path),
    )
    .map_err(TinyClefError::HeadNotValidated)?;
    let readout_program = tiny_clef
        .head_layout
        .readout_program()
        .map_err(TinyClefError::Clef)?;
    let reference_readout_program =
        ReferenceReadoutProgram::read(&readout_program, &head_checkpoint)
            .map_err(TinyClefError::ReadoutProgramNotReadable)?;

    Ok(TinyDecisionEngine {
        engine: TinyEngineThreadParts::for_byte_level_transformer(
            transformer,
            tiny_byte_level_capacity_plan(),
        )
        .map(|engine_thread_parts| TinyEngineThreadParts {
            hidden_state_readout: ReferenceHiddenStateReadout::Program(reference_readout_program),
            ..engine_thread_parts
        })
        .and_then(TinyEngineThreadParts::into_engine)
        .map_err(TinyClefError::EngineNotBuildable)?,
        decision_codec: OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
            .map(
                |OpenedTokenizer {
                     model_tokenizer, ..
                 }| model_tokenizer,
            )
            .map_err(TinyClefError::TokenizerNotOpenable)
            .and_then(|tokenizer| {
                ClefDecisionCodec::read(
                    &tiny_clef,
                    &backbone_checkpoint,
                    &head_checkpoint,
                    &readout_program,
                    tokenizer,
                )
                .map_err(TinyClefError::Clef)
            })?,
    })
}
