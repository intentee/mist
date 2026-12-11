use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn shard_truncated_inside_its_length_prefix_is_unreadable() {
    assert!(matches!(
        WrittenShard::write_bytes(&[0, 1, 2, 3])
            .unwrap()
            .validate_against_tiny_hybrid_decoder()
            .unwrap(),
        Err(SafetensorsCheckpointError::ShardUnreadable { .. })
    ));
}
