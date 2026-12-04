use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn joining_checkpoints_that_both_consume_a_tensor_is_rejected() {
    let first_shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();
    let second_shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();
    let first_checkpoint = first_shard
        .validate_against_tiny_qwen3_5_architecture()
        .unwrap();
    let second_checkpoint = second_shard
        .validate_against_tiny_qwen3_5_architecture()
        .unwrap();
    let first_tensor_name = second_checkpoint.tensors.keys().next().unwrap().clone();

    assert!(matches!(
        first_checkpoint.joined(second_checkpoint),
        Err(SafetensorsCheckpointError::TensorInBothCheckpoints {
            name,
            shard_path_in_first_checkpoint,
            shard_path_in_second_checkpoint,
        }) if name == first_tensor_name
            && shard_path_in_first_checkpoint == first_shard.path
            && shard_path_in_second_checkpoint == second_shard.path
    ));
}
