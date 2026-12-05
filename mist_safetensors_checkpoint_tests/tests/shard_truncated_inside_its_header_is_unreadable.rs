use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn shard_truncated_inside_its_header_is_unreadable() {
    assert!(matches!(
        WrittenShard::write_bytes(&64_u64.to_le_bytes())
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::ShardUnreadable { .. })
    ));
}
