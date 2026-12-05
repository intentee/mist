use std::num::NonZeroU16;
use std::slice;

use mist_decision_decision2::decision2_head::Decision2Head;
use mist_decision_decision2::decision2_head_layout::Decision2HeadLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_safetensors_checkpoint_tests::explicit_tensor::ExplicitTensor;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

use crate::tiny_decision2_error::TinyDecision2Error;

/// # Errors
///
/// Returns the [`TinyDecision2Error`] of an explicit head shard that cannot be written or read.
pub fn explicit_decision2_head() -> Result<Decision2Head, TinyDecision2Error> {
    let layout = Decision2HeadLayout {
        hidden_dimension: NonZeroU16::MIN.saturating_add(1),
        head_dimension: NonZeroU16::MIN,
        layer_norm_epsilon: 0.0,
        dtype: &F32Dtype,
    };

    WrittenShard::write_explicit(
        &layout.tensor_schemas(),
        &[
            ExplicitTensor {
                name: "candidate_mlp.bias".to_owned(),
                values: vec![0.0],
            },
            ExplicitTensor {
                name: "candidate_mlp.weight".to_owned(),
                values: vec![10.0, 0.0],
            },
            ExplicitTensor {
                name: "candidate_norm.bias".to_owned(),
                values: vec![0.0, 0.0],
            },
            ExplicitTensor {
                name: "candidate_norm.weight".to_owned(),
                values: vec![1.0, 1.0],
            },
            ExplicitTensor {
                name: "key.weight".to_owned(),
                values: vec![1.0, 0.0],
            },
            ExplicitTensor {
                name: "query.weight".to_owned(),
                values: vec![1.0, 0.0],
            },
            ExplicitTensor {
                name: "query_mlp.weight".to_owned(),
                values: vec![0.0, 0.0],
            },
            ExplicitTensor {
                name: "query_norm.bias".to_owned(),
                values: vec![0.0, 0.0],
            },
            ExplicitTensor {
                name: "query_norm.weight".to_owned(),
                values: vec![1.0, 1.0],
            },
            ExplicitTensor {
                name: "scalar.weight".to_owned(),
                values: vec![0.5],
            },
        ],
    )
    .map_err(TinyDecision2Error::ShardNotWritten)
    .and_then(|WrittenShard { path, .. }| {
        Decision2Head::read(slice::from_ref(&path), &layout).map_err(TinyDecision2Error::Decision2)
    })
}
