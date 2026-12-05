use std::path::PathBuf;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::validate_shards_against_tiny_qwen3_5_architecture::validate_shards_against_tiny_qwen3_5_architecture;

#[test]
fn nonexistent_shard_is_unreadable() {
    assert!(matches!(
        validate_shards_against_tiny_qwen3_5_architecture(&[PathBuf::from("/nonexistent/shard")])
            .unwrap(),
        Err(SafetensorsCheckpointError::ShardUnreadable { .. })
    ));
}
