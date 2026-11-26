use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef::clef_joint_head::ClefJointHead;
use mist_decision_clef_tests::tiny_clef_head_layout::tiny_clef_head_layout;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn head_checkpoint_that_cannot_be_loaded_is_reported() {
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();

    assert!(matches!(
        ClefJointHead::read(&[shard.path], tiny_clef_head_layout()),
        Err(ClefError::HeadCheckpointNotLoadable(_))
    ));
}
