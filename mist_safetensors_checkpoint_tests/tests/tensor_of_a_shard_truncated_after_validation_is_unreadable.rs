use std::fs::write;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::tiny_hybrid_embedding_name::tiny_hybrid_embedding_name;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_of_a_shard_truncated_after_validation_is_unreadable() {
    let shard = WrittenShard::write_tiny_hybrid_synthetic_shard().unwrap();
    let checkpoint = shard
        .validate_against_tiny_hybrid_decoder()
        .unwrap()
        .unwrap();

    write(&shard.path, []).unwrap();

    assert!(matches!(
        checkpoint
            .tensor(&tiny_hybrid_embedding_name())
            .unwrap()
            .read_bytes(),
        Err(SafetensorsCheckpointError::TensorUnreadable { .. })
    ));
}
