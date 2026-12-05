use serde_json::json;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

#[test]
fn header_that_is_not_a_json_object_is_rejected() {
    let bytes = SafetensorsShardContents::encode_header_and_data(&json!([1, 2]), &[]).unwrap();

    assert!(matches!(
        WrittenShard::write_bytes(&bytes)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::HeaderUnparsable { .. })
    ));
}
