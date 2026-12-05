use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

use mist_safetensors_checkpoint_tests::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn tensor_whose_data_extends_beyond_its_shard_is_rejected() {
    let mut contents = tiny_architecture_shard_contents().unwrap();

    contents.data.pop();

    assert!(matches!(
        WrittenShard::write(&contents)
            .unwrap()
            .validate_against_tiny_qwen3_5_architecture().unwrap(),
        Err(SafetensorsCheckpointError::TensorDataBeyondShardEnd { name, .. }) if name == "model.language_model.norm.weight"
    ));
}
