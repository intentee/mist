use std::path::PathBuf;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::validate_shards_against_tiny_hybrid_decoder::validate_shards_against_tiny_hybrid_decoder;

#[test]
fn nonexistent_shard_is_unreadable() {
    assert!(matches!(
        validate_shards_against_tiny_hybrid_decoder(&[PathBuf::from("/nonexistent/shard")])
            .unwrap(),
        Err(SafetensorsCheckpointError::ShardUnreadable { .. })
    ));
}
