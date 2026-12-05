use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents_with_header_entry::tiny_architecture_shard_contents_with_header_entry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn metadata_that_is_not_a_string_map_is_rejected() {
    let contents =
        tiny_architecture_shard_contents_with_header_entry("__metadata__", json!({"format": 1}))
            .unwrap();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::HeaderUnparsable { .. })
    ));
}
