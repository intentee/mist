use std::slice;

use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef::clef_joint_head::ClefJointHead;
use mist_decision_clef_tests::tiny_clef::TinyClef;
use mist_decision_clef_tests::tiny_clef_checkpoint::TinyClefCheckpoint;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn head_checkpoint_that_cannot_be_loaded_is_reported() {
    let tiny_clef = TinyClef::default();
    let head_checkpoint = {
        let TinyClefCheckpoint { head_shard, .. } = TinyClefCheckpoint::write(&tiny_clef).unwrap();

        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &tiny_clef.head_layout.checked_tensor_schemas().unwrap(),
            slice::from_ref(&head_shard.path),
        )
        .unwrap()
    };

    assert!(matches!(
        ClefJointHead::read(
            &head_checkpoint,
            tiny_clef.head_layout,
            &tiny_clef.head_layout.readout_program().unwrap()
        ),
        Err(ClefError::HeadCheckpointNotLoadable(_))
    ));
}
