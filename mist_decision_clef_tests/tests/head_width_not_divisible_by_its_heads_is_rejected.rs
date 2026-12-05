use std::num::NonZeroU16;
use std::slice;

use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef::clef_head_layout::ClefHeadLayout;
use mist_decision_clef::clef_joint_head::ClefJointHead;
use mist_decision_clef_tests::tiny_clef_head_layout::tiny_clef_head_layout;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn head_width_not_divisible_by_its_heads_is_rejected() {
    let layout = ClefHeadLayout {
        attention_head_count: NonZeroU16::MIN.saturating_add(2),
        ..tiny_clef_head_layout()
    };
    let tensor_schemas = layout.checked_tensor_schemas().unwrap();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 3 }
            .generate_contents(&tensor_schemas)
            .unwrap(),
    )
    .unwrap();

    assert!(matches!(
        ClefJointHead::read(
            &ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                &tensor_schemas,
                slice::from_ref(&shard.path)
            )
            .unwrap(),
            layout,
            &layout.readout_program().unwrap()
        ),
        Err(ClefError::WidthNotDivisibleByAttentionHeadCount {
            width: 4,
            attention_head_count: 3
        })
    ));
}
