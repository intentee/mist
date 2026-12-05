use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents_with_header_entry::tiny_architecture_shard_contents_with_header_entry;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_whose_offsets_end_before_they_begin_is_rejected() {
    let contents = tiny_architecture_shard_contents_with_header_entry(
        "model.language_model.norm.weight",
        json!({"dtype": "BF16", "shape": [8], "data_offsets": [8, 4]}),
    )
    .unwrap();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::TensorOffsetsInvalid { .. })
    ));
}
