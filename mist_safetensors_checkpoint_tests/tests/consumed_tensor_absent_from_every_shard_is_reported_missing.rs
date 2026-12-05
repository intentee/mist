use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn consumed_tensor_absent_from_every_shard_is_reported_missing() {
    let mut contents = tiny_architecture_shard_contents().unwrap();

    contents.header.remove("model.language_model.norm.weight");

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture().unwrap(),
        Err(SafetensorsCheckpointError::ConsumedTensorMissing { name }) if name == "model.language_model.norm.weight"
    ));
}
