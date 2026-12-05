use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::validate_shards_against_tiny_qwen3_5_architecture::validate_shards_against_tiny_qwen3_5_architecture;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_stored_in_two_shards_is_rejected() {
    let contents = tiny_architecture_shard_contents().unwrap();
    let first = WrittenShard::write(&contents).unwrap();
    let second = WrittenShard::write(&contents).unwrap();

    assert!(matches!(
        validate_shards_against_tiny_qwen3_5_architecture(&[first.path, second.path]).unwrap(),
        Err(SafetensorsCheckpointError::TensorInMultipleShards { .. })
    ));
}
