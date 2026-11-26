use std::num::NonZeroU16;

use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2::decision2_head::Decision2Head;
use mist_decision_decision2::decision2_head_layout::Decision2HeadLayout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn decision2_head_checkpoint_that_cannot_be_loaded_is_reported() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();

    assert!(matches!(
        Decision2Head::read(
            &[shard.path],
            &Decision2HeadLayout {
                hidden_dimension: NonZeroU16::MIN,
                head_dimension: NonZeroU16::MIN,
                layer_norm_epsilon: 1e-5,
                dtype: &F32Dtype,
            }
        ),
        Err(Decision2Error::HeadCheckpointNotLoadable(_))
    ));
}
