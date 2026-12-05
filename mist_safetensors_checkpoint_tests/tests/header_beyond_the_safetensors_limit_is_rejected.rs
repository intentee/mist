use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn header_beyond_the_safetensors_limit_is_rejected() {
    assert!(matches!(
        WrittenShard::write_bytes(&100_000_001_u64.to_le_bytes())
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture()
            .unwrap(),
        Err(SafetensorsCheckpointError::HeaderTooLarge {
            declared_header_bytes: 100_000_001,
            ..
        })
    ));
}
