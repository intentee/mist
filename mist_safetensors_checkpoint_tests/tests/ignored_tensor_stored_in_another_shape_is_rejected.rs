use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents_with_header_entry::tiny_architecture_shard_contents_with_header_entry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn ignored_tensor_stored_in_another_shape_is_rejected() {
    let contents = tiny_architecture_shard_contents_with_header_entry(
        "mtp.norm.weight",
        json!({"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}),
    )
    .unwrap();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture().unwrap(),
        Err(SafetensorsCheckpointError::TensorShapeMismatch { name, .. }) if name == "mtp.norm.weight"
    ));
}
