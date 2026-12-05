use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents_with_header_entry::tiny_architecture_shard_contents_with_header_entry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_entry_with_an_unknown_field_is_rejected() {
    let contents = tiny_architecture_shard_contents_with_header_entry(
        "extra",
        json!({"dtype": "BF16", "shape": [1], "data_offsets": [0, 2], "unknown": 1}),
    )
    .unwrap();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::TensorEntryUnparsable { .. })
    ));
}
