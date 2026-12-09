use std::num::NonZeroU16;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::slice;

use mist_decision_kev::kev_backbone_layout_and_schemas::KevBackboneLayoutAndSchemas;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_f64_transformer_qwen3_5_loader::qwen3_5_reference_model::Qwen3_5ReferenceModel;
use mist_lora_adapter_declaration::lora_adapted_decoder::LoraAdaptedDecoder;
use mist_lora_adapter_declaration::lora_adapter_layout::LoraAdapterLayout;
use mist_model_architecture_qwen3_5_tests::tiny_byte_level_qwen3_5_architecture::tiny_byte_level_qwen3_5_architecture;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_synchronous_decision_test_driver::tiny_decision_engine::TinyDecisionEngine;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

use crate::tiny_kev_error::TinyKevError;
use crate::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use crate::tiny_kev_prompt::tiny_kev_prompt;
use crate::written_kev_pointer_head::WrittenKevPointerHead;

/// # Errors
///
/// Returns the [`TinyKevError`] of a tiny Kev model, head, tokenizer or engine that cannot be built.
pub fn tiny_kev_decision_engine() -> Result<TinyDecisionEngine<KevDecisionCodec>, TinyKevError> {
    let architecture = tiny_byte_level_qwen3_5_architecture();
    let lora_adapter_layout =
        LoraAdapterLayout::new(NonZeroU32::MIN.saturating_add(1), 4.0, &F32Dtype);
    let KevBackboneLayoutAndSchemas {
        adapted_decoder_layout,
        backbone_tensor_schemas,
    } = KevBackboneLayoutAndSchemas::new(&architecture, &lora_adapter_layout)
        .map_err(TinyKevError::Kev)?;
    let lora_adapted_decoder = LoraAdaptedDecoder {
        lora_adapter_layout: &lora_adapter_layout,
        adapted_decoder_layout: &adapted_decoder_layout,
    };
    let base_shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&backbone_tensor_schemas)
            .map_err(TinyKevError::ShardNotGenerated)?,
    )
    .map_err(TinyKevError::ShardNotWritten)?;
    let adapter_shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 2 }
            .generate_contents(&lora_adapted_decoder.adapter_tensor_schemas())
            .map_err(TinyKevError::ShardNotGenerated)?,
    )
    .map_err(TinyKevError::ShardNotWritten)?;
    let model = Qwen3_5ReferenceModel::load_with_lora_adapter(
        &backbone_tensor_schemas,
        slice::from_ref(&base_shard.path),
        &lora_adapted_decoder,
        slice::from_ref(&adapter_shard.path),
    )
    .map_err(TinyKevError::ModelNotLoadable)?;
    let engine = TinyEngineThreadParts::for_byte_level_transformer(
        model.transformer,
        tiny_byte_level_capacity_plan(),
    )
    .and_then(TinyEngineThreadParts::into_engine)
    .map_err(TinyKevError::EngineNotBuildable)?;
    let head_archive = WrittenKevPointerHead::write(&tiny_kev_pointer_head_entries(8, 2))
        .map_err(TinyKevError::HeadNotWritten)?;
    let pointer_head = KevPointerHead::read(
        &head_archive.path,
        &KevPointerHeadLayout {
            record_directory: "head",
            hidden_dimension: NonZeroUsize::MIN.saturating_add(7),
            pointer_dimension: NonZeroU16::MIN.saturating_add(1),
            ignored_entry_keys: &["lora"],
        },
    )
    .map_err(TinyKevError::Kev)?;

    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .map(
            |OpenedTokenizer {
                 model_tokenizer, ..
             }| model_tokenizer,
        )
        .map_err(TinyKevError::TokenizerNotOpenable)?;

    Ok(TinyDecisionEngine {
        engine,
        decision_codec: KevDecisionCodec {
            prompt: tiny_kev_prompt(&tokenizer).map_err(TinyKevError::Kev)?,
            pointer_head,
            tokenizer,
        },
    })
}
