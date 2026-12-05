use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents_with_header_entry::tiny_architecture_shard_contents_with_header_entry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_neither_consumed_nor_ignored_is_rejected() {
    let contents = tiny_architecture_shard_contents_with_header_entry(
        "model.language_model.unknown.weight",
        json!({"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}),
    )
    .unwrap();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture().unwrap(),
        Err(SafetensorsCheckpointError::TensorNeitherConsumedNorIgnored { name, .. }) if name == "model.language_model.unknown.weight"
    ));
}
