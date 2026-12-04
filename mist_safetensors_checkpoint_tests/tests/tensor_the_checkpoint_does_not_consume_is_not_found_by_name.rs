use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_the_checkpoint_does_not_consume_is_not_found_by_name() {
    let shard = WrittenShard::write(&tiny_architecture_shard_contents().unwrap()).unwrap();
    let checkpoint = shard.validate_against_tiny_qwen3_5_architecture().unwrap();

    assert!(matches!(
        checkpoint.tensor("mtp.norm.weight"),
        Err(SafetensorsCheckpointError::TensorNotConsumed { name }) if name == "mtp.norm.weight"
    ));
}
