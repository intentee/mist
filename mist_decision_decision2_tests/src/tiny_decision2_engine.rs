use std::collections::BTreeMap;
use std::num::NonZeroU16;
use std::slice;

use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_head::Decision2Head;
use mist_decision_decision2::decision2_head_layout::Decision2HeadLayout;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_engine_driver_tests::tiny_decision_engine::TinyDecisionEngine;
use mist_engine_driver_tests::tiny_engine_driver_error::TinyEngineDriverError;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::tiny_decision2_error::TinyDecision2Error;
use crate::tiny_decision2_prompt_format::tiny_decision2_prompt_format;

/// # Errors
///
/// Returns the [`TinyDecision2Error`] of a tiny engine, head or tokenizer that cannot be built.
pub fn tiny_decision2_engine(
    engine_parts: Result<TinyEngineDriverParts, TinyEngineDriverError>,
) -> Result<TinyDecisionEngine<Decision2DecisionCodec>, TinyDecision2Error> {
    let head_layout = Decision2HeadLayout {
        hidden_dimension: NonZeroU16::MIN.saturating_add(7),
        head_dimension: NonZeroU16::MIN.saturating_add(1),
        layer_norm_epsilon: 1e-5,
        dtype: &F32Dtype,
    };
    let head_shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 3 }
            .generate_contents(&head_layout)
            .map_err(TinyDecision2Error::ShardNotGenerated)?,
    )
    .map_err(TinyDecision2Error::ShardNotWritten)?;

    Ok(TinyDecisionEngine {
        engine: engine_parts
            .and_then(TinyEngineDriverParts::into_engine)
            .map_err(TinyDecision2Error::EngineNotBuildable)?,
        decision_codec: Decision2DecisionCodec {
            prompt_format: tiny_decision2_prompt_format(),
            head: Decision2Head::read(slice::from_ref(&head_shard.path), &head_layout)
                .map_err(TinyDecision2Error::Decision2)?,
            score_bias: Decision2ScoreBias {
                level_offsets: BTreeMap::new(),
            },
            readout_temperature: 1.0,
            tokenizer: TokenizerDocument::read(&tiny_byte_level_tokenizer_path())
                .map_err(TinyDecision2Error::TokenizerDocumentNotReadable)
                .and_then(|tokenizer_document| {
                    ModelTokenizer::new(&tokenizer_document)
                        .map_err(TinyDecision2Error::TokenizerNotOpenable)
                })?,
        },
    })
}
